"""
Ryu 信任感知 SDN 控制器

基于 L2 自学习交换机扩展:
  - REST API: 拓扑状态、流统计暴露
  - 周期性统计采集与缓存
  - 信任路由决策接收接口
  - 支持外部信任引擎通过 HTTP 交互

OpenFlow 1.3 兼容
"""
import json
import time
import threading
from collections import defaultdict

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ether_types, arp, ipv4
from ryu.topology import event as topo_event
from ryu.topology.api import get_switch, get_link, get_host
from ryu.app.wsgi import ControllerBase, WSGIApplication, route


# REST API 实例名
TRUST_API_INSTANCE_NAME = 'trust_routing_api'


class TrustAwareSwitch(app_manager.RyuApp):
    """
    信任感知 SDN 控制器

    核心功能:
      - L2 自学习交换（基础转发）
      - 拓扑发现（LLDP）
      - 流统计周期性采集
      - REST API 暴露拓扑和统计数据
      - 信任路由决策执行
    """
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super(TrustAwareSwitch, self).__init__(*args, **kwargs)

        # MAC 地址表: {dpid: {mac: port}}
        self.mac_to_port = {}

        # 拓扑信息缓存
        self.topo_switches = {}   # {dpid: {...}}
        self.topo_links = []      # [(src_dpid, src_port, dst_dpid, dst_port)]
        self.topo_hosts = {}      # {mac: {dpid, port, ip}}

        # 流统计缓存: {(dpid, in_port, eth_dst): {tx_packets, tx_bytes, ...}}
        self.flow_stats = {}
        self.flow_stats_prev = {}
        self.flow_stats_lock = threading.Lock()

        # 端口统计缓存: {(dpid, port_no): {tx_packets, rx_packets, ...}}
        self.port_stats = {}
        self.port_stats_prev = {}

        # 信任路由配置
        self.trust_routes = {}    # {(src_ip, dst_ip): [switch_path]}

        # 周期性统计采集
        self.stats_thread = threading.Thread(target=self._periodic_stats, daemon=True)
        self.stats_thread.start()

        # 注册 REST API
        wsgi = kwargs.get('wsgi')
        if wsgi:
            wsgi.register(TrustRoutingAPI, {TRUST_API_INSTANCE_NAME: self})
            self.logger.info("REST API 已注册: /trust/topology, /trust/stats/flow, /trust/routing/update")

    # ========== 交换机连接处理 ==========

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        """交换机连接时安装默认流表项"""
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        dpid = datapath.id
        self.mac_to_port.setdefault(dpid, {})

        # table-miss: 未匹配的包发送到控制器
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(
            ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER
        )]
        self._add_flow(datapath, 0, match, actions)

        self.logger.info(f"交换机 {dpid} 已连接, table-miss 流表已安装")

        # 立即请求端口统计
        self._request_port_stats(datapath)

    # ========== 流表操作 ==========

    def _add_flow(self, datapath, priority, match, actions,
                  idle_timeout=60, hard_timeout=0):
        """向交换机下发流表项"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(
            ofproto.OFPIT_APPLY_ACTIONS, actions
        )]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            match=match,
            idle_timeout=idle_timeout,
            hard_timeout=hard_timeout,
            instructions=inst,
        )
        datapath.send_msg(mod)

    def _delete_flow(self, datapath, match):
        """从交换机删除流表项"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        mod = parser.OFPFlowMod(
            datapath=datapath,
            command=ofproto.OFPFC_DELETE,
            out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY,
            match=match,
        )
        datapath.send_msg(mod)

    # ========== 数据包处理 ==========

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        """收到 Packet-In: 学习 MAC + 转发"""
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        dpid = datapath.id
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]

        if eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return  # LLDP 由拓扑发现模块处理

        dst_mac = eth.dst
        src_mac = eth.src

        # 学习源 MAC
        self.mac_to_port[dpid][src_mac] = in_port

        # ARP 泛洪
        if eth.ethertype == ether_types.ETH_TYPE_ARP:
            actions = [parser.OFPActionOutput(ofproto.OFPP_FLOOD)]
            out = parser.OFPPacketOut(
                datapath=datapath,
                buffer_id=msg.buffer_id,
                in_port=in_port,
                actions=actions,
                data=msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None,
            )
            datapath.send_msg(out)
            return

        # 查找目的 MAC
        if dst_mac in self.mac_to_port[dpid]:
            out_port = self.mac_to_port[dpid][dst_mac]
        else:
            out_port = ofproto.OFPP_FLOOD

        actions = [parser.OFPActionOutput(out_port)]

        # 已知单播 → 下发精确流表
        if out_port != ofproto.OFPP_FLOOD:
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst_mac)
            self._add_flow(datapath, 1, match, actions)

        # 转发数据包
        data = msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=data,
        )
        datapath.send_msg(out)

    # ========== 拓扑发现 ==========

    @set_ev_cls(topo_event.EventSwitchEnter)
    def _switch_enter_handler(self, ev):
        """新交换机加入拓扑"""
        for sw in ev.switches:
            self.topo_switches[sw.dp.id] = {
                'ports': [p.port_no for p in sw.ports],
                'dp': sw.dp,
            }
            self.logger.info(f"拓扑: 交换机 {sw.dp.id} 加入")

    @set_ev_cls(topo_event.EventLinkAdd)
    def _link_add_handler(self, ev):
        """新链路加入拓扑"""
        for link in ev.links:
            entry = (
                link.src.dpid, link.src.port_no,
                link.dst.dpid, link.dst.port_no,
            )
            if entry not in self.topo_links:
                self.topo_links.append(entry)
                self.logger.info(
                    f"拓扑: 链路 {link.src.dpid}:{link.src.port_no}"
                    f" -> {link.dst.dpid}:{link.dst.port_no}"
                )

    @set_ev_cls(topo_event.EventHostAdd)
    def _host_add_handler(self, ev):
        """新主机加入拓扑"""
        for host in ev.hosts:
            mac = host.mac
            dpid = host.port.dpid
            port_no = host.port.port_no
            ip_list = list(host.ipv4) if host.ipv4 else []
            self.topo_hosts[mac] = {
                'dpid': dpid,
                'port': port_no,
                'ip': ip_list[0] if ip_list else None,
            }
            self.logger.info(f"拓扑: 主机 {mac} @ s{dpid}:{port_no} IP={ip_list}")

    # ========== 统计采集 ==========

    def _request_stats(self, datapath):
        """请求流统计和端口统计"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)
        self._request_port_stats(datapath)

    def _request_port_stats(self, datapath):
        """请求端口统计"""
        parser = datapath.ofproto_parser
        req = parser.OFPPortStatsRequest(datapath, 0, datapath.ofproto.OFPP_ANY)
        datapath.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev):
        """接收流统计回复"""
        body = ev.msg.body
        dpid = ev.msg.datapath.id
        with self.flow_stats_lock:
            # 备份上一周期的数据
            for key in list(self.flow_stats.keys()):
                if key[0] == dpid:
                    self.flow_stats_prev[key] = self.flow_stats[key]

            for stat in body:
                match = stat.match
                in_port = match.get('in_port', 0)
                eth_dst = match.get('eth_dst', '00:00:00:00:00:00')
                key = (dpid, in_port, eth_dst)
                self.flow_stats[key] = {
                    'packet_count': stat.packet_count,
                    'byte_count': stat.byte_count,
                    'duration_sec': stat.duration_sec,
                    'duration_nsec': stat.duration_nsec,
                    'priority': stat.priority,
                }

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats_reply_handler(self, ev):
        """接收端口统计回复"""
        body = ev.msg.body
        dpid = ev.msg.datapath.id

        for key in list(self.port_stats.keys()):
            if key[0] == dpid:
                self.port_stats_prev[key] = self.port_stats[key]

        for stat in body:
            key = (dpid, stat.port_no)
            self.port_stats[key] = {
                'tx_packets': stat.tx_packets,
                'rx_packets': stat.rx_packets,
                'tx_bytes': stat.tx_bytes,
                'rx_bytes': stat.rx_bytes,
                'tx_dropped': stat.tx_dropped,
                'rx_dropped': stat.rx_dropped,
                'tx_errors': stat.tx_errors,
                'rx_errors': stat.rx_errors,
            }

    def _periodic_stats(self):
        """周期性统计采集线程 — 每 5 秒采集一次"""
        while True:
            time.sleep(5)
            for dpid, sw_info in list(self.topo_switches.items()):
                dp = sw_info.get('dp')
                if dp:
                    try:
                        self._request_stats(dp)
                    except Exception:
                        pass

    # ========== 流量生成辅助 ==========

    def generate_traffic(self, src_host: str, dst_host: str, count: int = 1):
        """
        生成主机间流量（用于实验）

        参数:
          src_host: 源主机名 (如 "h1")
          dst_host: 目的主机名 (如 "h2")
          count: ping 包数量
        """
        import subprocess
        # 通过 Mininet CLI 执行 ping
        cmd = f"echo 'admin' | sudo -S mn -c 2>/dev/null; "
        cmd += f"echo 'admin' | sudo -S ip netns exec {src_host} "
        cmd += f"ping -c {count} {dst_host}"
        subprocess.run(["bash", "-c", cmd], capture_output=True)

    # ========== 拓扑数据获取接口 ==========

    def get_topology_dict(self) -> dict:
        """获取当前拓扑的 JSON 可序列化表示"""
        switches = {}
        for dpid, info in self.topo_switches.items():
            switches[str(dpid)] = {'ports': info['ports']}

        links = []
        for src_dpid, src_port, dst_dpid, dst_port in self.topo_links:
            links.append({
                'src_dpid': src_dpid,
                'src_port': src_port,
                'dst_dpid': dst_dpid,
                'dst_port': dst_port,
            })

        hosts = {}
        for mac, info in self.topo_hosts.items():
            hosts[mac] = {
                'dpid': info['dpid'],
                'port': info['port'],
                'ip': info.get('ip'),
            }

        return {
            'switches': switches,
            'links': links,
            'hosts': hosts,
            'timestamp': time.time(),
        }

    def get_flow_stats_dict(self) -> dict:
        """获取流统计的 JSON 可序列化表示"""
        with self.flow_stats_lock:
            flows = {}
            for (dpid, in_port, eth_dst), stats in self.flow_stats.items():
                key = f"{dpid}:{in_port}:{eth_dst}"
                prev = self.flow_stats_prev.get((dpid, in_port, eth_dst), {})
                # 计算速率
                prev_pkts = prev.get('packet_count', stats['packet_count'])
                prev_bytes = prev.get('byte_count', stats['byte_count'])
                duration = max(
                    stats['duration_sec'] - prev.get('duration_sec', 0), 1
                )
                flows[key] = {
                    'dpid': dpid,
                    'in_port': in_port,
                    'eth_dst': eth_dst,
                    'packet_count': stats['packet_count'],
                    'byte_count': stats['byte_count'],
                    'packet_rate': (stats['packet_count'] - prev_pkts) / duration,
                    'byte_rate': (stats['byte_count'] - prev_bytes) / duration,
                    'duration_sec': stats['duration_sec'],
                }

        ports = {}
        for (dpid, port_no), stats in self.port_stats.items():
            key = f"{dpid}:{port_no}"
            prev = self.port_stats_prev.get((dpid, port_no), {})
            ports[key] = {
                'dpid': dpid,
                'port_no': port_no,
                'tx_packets': stats['tx_packets'],
                'rx_packets': stats['rx_packets'],
                'tx_bytes': stats['tx_bytes'],
                'rx_bytes': stats['rx_bytes'],
                'tx_dropped': stats.get('tx_dropped', 0),
                'rx_dropped': stats.get('rx_dropped', 0),
            }

        return {
            'flows': flows,
            'ports': ports,
            'timestamp': time.time(),
        }


class TrustRoutingAPI(ControllerBase):
    """
    信任路由 REST API

    GET  /trust/topology        — 获取当前网络拓扑
    GET  /trust/stats/flow      — 获取流统计
    GET  /trust/stats/port      — 获取端口统计
    POST /trust/routing/update  — 下发信任路由决策
    """

    def __init__(self, req, link, data, **config):
        super(TrustRoutingAPI, self).__init__(req, link, data, **config)
        self.trust_app = data[TRUST_API_INSTANCE_NAME]

    @route('trust', '/trust/topology', methods=['GET'])
    def get_topology(self, req, **kwargs):
        """获取当前网络拓扑"""
        topo = self.trust_app.get_topology_dict()
        body = json.dumps(topo, indent=2)
        return self._json_response(body)

    @route('trust', '/trust/stats/flow', methods=['GET'])
    def get_flow_stats(self, req, **kwargs):
        """获取流统计（含速率）"""
        stats = self.trust_app.get_flow_stats_dict()
        body = json.dumps(stats, indent=2)
        return self._json_response(body)

    @route('trust', '/trust/routing/update', methods=['POST'])
    def update_routing(self, req, **kwargs):
        """
        接收信任路由决策并下发流表

        请求体格式:
        {
          "flows": [
            {
              "src_ip": "10.0.0.1",
              "dst_ip": "10.0.0.2",
              "path": ["s1"],
              "trust_score": 0.85,
              "priority": 10
            }
          ]
        }
        """
        try:
            data = json.loads(req.body)
        except json.JSONDecodeError:
            return self._json_response(
                json.dumps({"error": "Invalid JSON"}), status=400
            )

        flows = data.get('flows', [])
        installed = 0

        for flow in flows:
            src_ip = flow.get('src_ip')
            dst_ip = flow.get('dst_ip')
            path_switches = flow.get('path', [])
            priority = flow.get('priority', 10)

            if not src_ip or not dst_ip or not path_switches:
                continue

            # 为路径上的每个交换机下发流表
            for sw_name in path_switches:
                dpid = self._resolve_dpid(sw_name)
                if dpid is None:
                    continue

                sw_info = self.trust_app.topo_switches.get(dpid)
                if sw_info is None or sw_info.get('dp') is None:
                    continue

                datapath = sw_info['dp']
                parser = datapath.ofproto_parser

                # 匹配: IP 源 + 目的
                match = parser.OFPMatch(
                    eth_type=ether_types.ETH_TYPE_IP,
                    ipv4_src=src_ip,
                    ipv4_dst=dst_ip,
                )

                # 查找输出端口：找到路径中下一个交换机或目的主机
                out_port = self._resolve_out_port(
                    sw_name, path_switches, dst_ip
                )
                if out_port is None:
                    continue

                actions = [parser.OFPActionOutput(out_port)]
                self.trust_app._add_flow(
                    datapath, priority, match, actions,
                    idle_timeout=30,
                )
                installed += 1

        body = json.dumps({"status": "ok", "installed": installed})
        return self._json_response(body)

    def _resolve_dpid(self, sw_name: str):
        """将交换机名称（如 "s1"）解析为 dpid"""
        try:
            return int(sw_name[1:])
        except (ValueError, IndexError):
            pass
        # 尝试按 dpid 直接查找
        for dpid in self.trust_app.topo_switches:
            if str(dpid) == sw_name:
                return dpid
        return None

    def _resolve_out_port(self, sw_name: str, path: list, dst_ip: str):
        """
        解析输出端口

        如果当前交换机是路径最后一跳 → 输出到目的主机的端口
        否则 → 输出到下一跳交换机的端口
        """
        dpid = self._resolve_dpid(sw_name)
        if dpid is None:
            return None

        if sw_name == path[-1]:
            # 最后一跳 → 查找目的主机
            for mac, info in self.trust_app.topo_hosts.items():
                if info.get('ip') == dst_ip and info['dpid'] == dpid:
                    return info['port']
            return None

        # 中间跳 → 查找下一跳交换机的端口
        try:
            idx = path.index(sw_name)
            next_sw = path[idx + 1]
            next_dpid = self._resolve_dpid(next_sw)
        except (ValueError, IndexError):
            return None

        for src_dpid, src_port, dst_dpid, _ in self.trust_app.topo_links:
            if src_dpid == dpid and dst_dpid == next_dpid:
                return src_port
            if dst_dpid == dpid and src_dpid == next_dpid:
                # 反向链路需要查另一侧
                for s_dpid, s_port, d_dpid, _ in self.trust_app.topo_links:
                    if s_dpid == dpid and d_dpid == next_dpid:
                        return s_port

        return None

    def _json_response(self, body: str, status: int = 200):
        """构造 JSON HTTP 响应"""
        from ryu.app.wsgi import Response
        headers = [('Content-Type', 'application/json')]
        return Response(status=status, body=body, headers=headers)
