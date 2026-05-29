"""
实验拓扑生成器 — 支持参数化多交换机拓扑

从 basic_topo.py 扩展，支持:
  - 参数化多交换机拓扑（线性/树形/胖树）
  - 链路属性配置（带宽/延迟/丢包率）
  - 非交互模式（用于自动化实验）
  - 流量生成模式切换
"""
import sys
import os
import itertools
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch, Host
from mininet.cli import CLI
from mininet.log import setLogLevel, info, error
from mininet.link import TCLink


def build_linear_topo(
    switch_count: int = 1,
    hosts_per_switch: int = 3,
    bw: float = 10,
    delay: str = "2ms",
    loss: float = 0,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
) -> Mininet:
    """
    线性拓扑: s1 — s2 — s3 — ... ，每交换机下挂多个主机
    """
    net = Mininet(
        topo=None,
        switch=OVSSwitch,
        controller=RemoteController,
        link=TCLink,
        autoSetMacs=True,
    )

    info("*** 添加 Ryu 远程控制器\n")
    net.addController(
        "c0", controller=RemoteController,
        ip=controller_ip, port=controller_port
    )

    switches = []
    for i in range(switch_count):
        s = net.addSwitch(f"s{i + 1}")
        switches.append(s)
        info(f"*** 添加交换机 s{i + 1}\n")

    # 各交换机下挂主机
    host_idx = 1
    for sw in switches:
        for _ in range(hosts_per_switch):
            ip_addr = f"10.0.0.{host_idx}/24"
            h = net.addHost(f"h{host_idx}", ip=ip_addr)
            net.addLink(h, sw, bw=bw, delay=delay, loss=loss)
            host_idx += 1

    # 交换机间互连
    for i in range(switch_count - 1):
        net.addLink(
            switches[i], switches[i + 1],
            bw=bw, delay=delay, loss=loss
        )
        info(f"*** 添加链路 s{i + 1} <-> s{i + 2}\n")

    return net


def build_tree_topo(
    depth: int = 2,
    fanout: int = 2,
    hosts_per_leaf: int = 2,
    bw: float = 10,
    delay: str = "2ms",
    loss: float = 0,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
) -> Mininet:
    """
    树形拓扑: 根交换机 → 子交换机 → 叶交换机 → 主机
    """
    net = Mininet(
        topo=None,
        switch=OVSSwitch,
        controller=RemoteController,
        link=TCLink,
        autoSetMacs=True,
    )

    net.addController(
        "c0", controller=RemoteController,
        ip=controller_ip, port=controller_port
    )

    switch_id = 1
    host_id = 1

    # 逐层构建
    def build_layer(parents, current_depth):
        nonlocal switch_id, host_id
        if current_depth == depth:
            # 叶层 — 下挂主机
            for parent in parents:
                for _ in range(hosts_per_leaf):
                    h = net.addHost(f"h{host_id}", ip=f"10.0.0.{host_id}/24")
                    net.addLink(h, parent, bw=bw, delay=delay, loss=loss)
                    host_id += 1
            return

        children = []
        for parent in parents:
            for _ in range(fanout):
                s = net.addSwitch(f"s{switch_id}")
                switch_id += 1
                children.append(s)
                net.addLink(parent, s, bw=bw, delay=delay, loss=loss)
                info(f"*** 添加链路 s{switch_id - 1} <-> 父交换机\n")

        build_layer(children, current_depth + 1)

    root = net.addSwitch("s1")
    switch_id = 2
    build_layer([root], 1)

    return net


def build_mesh_topo(
    switch_count: int = 4,
    hosts_per_switch: int = 2,
    connectivity: float = 0.5,
    bw: float = 10,
    delay: str = "2ms",
    loss: float = 0,
    controller_ip: str = "127.0.0.1",
    controller_port: int = 6653,
) -> Mininet:
    """
    部分网格拓扑: 每对交换机以 probability=connectivity 相连
    """
    net = Mininet(
        topo=None,
        switch=OVSSwitch,
        controller=RemoteController,
        link=TCLink,
        autoSetMacs=True,
    )

    import random
    random.seed(42)

    net.addController(
        "c0", controller=RemoteController,
        ip=controller_ip, port=controller_port
    )

    switches = []
    for i in range(switch_count):
        s = net.addSwitch(f"s{i + 1}")
        switches.append(s)

    host_id = 1
    for sw in switches:
        for _ in range(hosts_per_switch):
            h = net.addHost(f"h{host_id}", ip=f"10.0.0.{host_id}/24")
            net.addLink(h, sw, bw=bw, delay=delay, loss=loss)
            host_id += 1

    # 随机互连
    for i in range(switch_count):
        for j in range(i + 1, switch_count):
            if random.random() < connectivity:
                net.addLink(
                    switches[i], switches[j],
                    bw=bw, delay=delay, loss=loss
                )
                info(f"*** 添加链路 s{i + 1} <-> s{j + 1}\n")

    return net


def get_host_pairs(net: Mininet) -> list:
    """获取网络中所有主机对（用于流量生成）"""
    hosts = [h for h in net.hosts if h.name.startswith('h')]
    return list(itertools.combinations([h.name for h in hosts], 2))


def run_topo(
    net: Mininet,
    interactive: bool = False,
    ping_test: bool = True,
) -> Mininet:
    """
    启动网络并运行

    参数:
      net: Mininet 网络对象
      interactive: 是否进入 CLI 交互模式
      ping_test: 是否运行 pingall 测试

    返回: 运行中的 Mininet 对象
    """
    info("*** 启动网络\n")
    net.start()

    if ping_test:
        info("*** 测试连通性 (pingall)\n")
        net.pingAll()

    if interactive:
        info("*** 进入 CLI 模式 (输入 exit 退出)\n")
        CLI(net)

    return net


def main():
    setLogLevel("info")

    import argparse
    parser = argparse.ArgumentParser(description="实验拓扑生成器")
    parser.add_argument("--topo", choices=["linear", "tree", "mesh"],
                        default="linear", help="拓扑类型")
    parser.add_argument("--switches", type=int, default=3, help="交换机数量")
    parser.add_argument("--hosts", type=int, default=3, help="每交换机主机数")
    parser.add_argument("--bw", type=float, default=10, help="链路带宽 (Mbps)")
    parser.add_argument("--delay", default="2ms", help="链路延迟")
    parser.add_argument("--loss", type=float, default=0, help="链路丢包率")
    parser.add_argument("--controller-ip", default="127.0.0.1")
    parser.add_argument("--controller-port", type=int, default=6653)
    parser.add_argument("--no-cli", action="store_true", help="非交互模式")
    parser.add_argument("--no-ping", action="store_true", help="跳过 ping 测试")

    args = parser.parse_args()

    kwargs = dict(
        bw=args.bw, delay=args.delay, loss=args.loss,
        controller_ip=args.controller_ip,
        controller_port=args.controller_port,
    )

    if args.topo == "linear":
        net = build_linear_topo(args.switches, args.hosts, **kwargs)
    elif args.topo == "tree":
        net = build_tree_topo(
            depth=args.switches, hosts_per_leaf=args.hosts, **kwargs
        )
    elif args.topo == "mesh":
        net = build_mesh_topo(args.switches, args.hosts, **kwargs)

    run_topo(net, interactive=not args.no_cli, ping_test=not args.no_ping)
    net.stop()


if __name__ == "__main__":
    main()
