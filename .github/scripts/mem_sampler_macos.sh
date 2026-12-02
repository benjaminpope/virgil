#!/bin/sh
# Log memory use every 10 s while the tests run (tests.yml, macOS): the VM
# page counts in MB, swap, the RSS of every Python process (the xdist
# workers; a framework build is spelled "Python") and the ten largest
# processes by phys_footprint (top's MEM column, which jetsam judges; RSS
# drops as pages are compressed). Evidence for the macOS worker crashes; the
# log is uploaded as an artifact.
#
# Native-stack watcher: a second loop watches for a hang dump (faulthandler's
# "Timeout (" in test-hang-<pid>.log, written at 240 s) and then, inside the
# 60 s before the 300 s kill, records the thread CPU states (ps -M) twice,
# then native stacks with sample, sudo -n sample, or lldb.
ps_bytes=$(sysctl -n hw.pagesize)  # 16384 on Apple Silicon
echo "[mem] hw.pagesize=$ps_bytes hw.memsize=$(sysctl -n hw.memsize)"

native_stacks() {
  pid=$1
  {
    echo "== ps -M #1 $(date +%T)"; ps -M -p "$pid" 2>&1
    echo "== ps cpu #1"; ps -o pid,%cpu,time,state -p "$pid" 2>&1
    sleep 5
    echo "== ps -M #2 $(date +%T)"; ps -M -p "$pid" 2>&1
    echo "== ps cpu #2"; ps -o pid,%cpu,time,state -p "$pid" 2>&1
  } > "ps-$pid.txt" 2>&1
  sample "$pid" 5 -file "sample-$pid.txt" > "sample-$pid.err" 2>&1
  if [ ! -s "sample-$pid.txt" ]; then
    echo "[native] sample failed: $(cat sample-$pid.err)"
    sudo -n sample "$pid" 5 -file "sample-$pid.txt" > "sample-$pid.err2" 2>&1
  fi
  if [ ! -s "sample-$pid.txt" ]; then
    echo "[native] sudo sample failed: $(cat sample-$pid.err2)"
    lldb -p "$pid" --batch -o "thread backtrace all" > "sample-$pid.txt" 2>&1 &
    lp=$!
    sleep 25
    kill "$lp" 2>/dev/null
    kill -CONT "$pid" 2>/dev/null  # lldb may leave the worker stopped
  fi
  echo "[native] $(date +%T) pid $pid done: $(wc -c < sample-$pid.txt 2>/dev/null) bytes"
}

watch_hangs() {
  while true; do
    for f in test-hang-*.log; do
      [ -f "$f" ] || continue
      pid=${f#test-hang-}; pid=${pid%.log}
      [ -e "native-started-$pid" ] && continue
      grep -q 'Timeout (' "$f" 2>/dev/null || continue
      touch "native-started-$pid"
      echo "[native] $(date +%T) hang dump in $f"
      native_stacks "$pid" &
    done
    sleep 5
  done
}
watch_hangs >> native-watch.log 2>&1 &

while true; do
  echo "[mem] $(date +%T) $(vm_stat | tr -d '.' | awk -F: -v ps="$ps_bytes" '/^Pages (free|active|inactive|wired down|occupied by compressor|speculative)/{gsub(/ /,"",$2); printf "%s=%dMB ", $1, $2*ps/1048576}') pressure=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null) swap: $(sysctl -n vm.swapusage 2>/dev/null)"
  ps -axo pid,rss,command | awk '/[Pp]ython/ {printf "[mem]   pid %s rss %dMB %s\n", $1, $2/1024, substr($0, index($0,$3), 60)}'
  top -l 1 -n 10 -o mem -stats pid,command,mem,rsize 2>/dev/null | awk '/^ *PID/{f=1} f' | sed 's/^/[mem]   top /'
  sleep 10
done
