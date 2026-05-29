#!/usr/bin/env python3
"""基础 Mininet 拓扑：单交换机 + 多主机，连接远程 Ryu 控制器"""

import os
import sys
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.link import TCLink


def basic_topo(switch_count=1, hosts_per_switch=3):
    """
    创建基础拓扑并启动 Mininet

    参数:
        switch_count: 交换机数量
        hosts_per_switch: 每交换机下的主机数
    """
    net = Mininet(
        topo=None,
        switch=OVSSwitch,
        controller=RemoteController,
        link=TCLink,
        autoSetMacs=True,
    )

    info("*** 添加 Ryu 远程控制器\n")
    c0 = net.addController("c0", controller=RemoteController, ip="127.0.0.1", port=6653)

    switches = []
    for i in range(switch_count):
        s = net.addSwitch(f"s{i+1}")
        switches.append(s)
        info(f"*** 添加交换机 s{i+1}\n")

    # 每交换机下添加主机
    host_idx = 1
    host_map = {}
    for i, sw in enumerate(switches):
        for j in range(hosts_per_switch):
            h = net.addHost(f"h{host_idx}", ip=f"10.0.0.{host_idx}/24")
            net.addLink(h, sw)
            host_map[f"h{host_idx}"] = sw
            host_idx += 1

    # 多交换机时互连
    if switch_count > 1:
        for i in range(switch_count - 1):
            net.addLink(switches[i], switches[i + 1])
            info(f"*** 添加链路 s{i+1} <-> s{i+2}\n")

    info("*** 启动网络\n")
    net.start()

    info("*** 测试连通性\n")
    net.pingAll()

    info("*** 进入 CLI 模式 (输入 exit 退出)\n")
    CLI(net)

    info("*** 停止网络\n")
    net.stop()


if __name__ == "__main__":
    setLogLevel("info")
    switch_count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    hosts_per_switch = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    basic_topo(switch_count, hosts_per_switch)
