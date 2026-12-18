#!/bin/sh
# Log memory use every 10 s while the tests run (tests.yml). Needs GNU free
# and procps ps: Linux only.
#
# Native-stack watcher: when tests/conftest.py's faulthandler writes a hang
# dump ("Timeout (" in test-hang-<pid>.log, shortly before that test's own
# timeout), print the Python stacks and a py-spy native stack of the worker
# to this step's log (xdist hides a worker's stderr, so the log would
# otherwise have neither) and keep a copy in native-<pid>.txt.
watch_hangs() {
  spy=$(command -v py-spy)
  while true; do
    for f in test-hang-*.log; do
      [ -f "$f" ] || continue
      pid=${f#test-hang-}; pid=${pid%.log}
      # Each new dump line is one more hang: a worker that survived an
      # earlier near-timeout (a slow test finishing in time) is watched again.
      n=$(grep -c 'Timeout (' "$f" 2>/dev/null)
      [ "${n:-0}" -gt "$(cat "native-count-$pid" 2>/dev/null || echo 0)" ] || continue
      echo "$n" > "native-count-$pid"
      {
        echo "[native] $(date +%T) hang dump of worker $pid ($f)"
        awk '/^--- /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$f"
        echo "[native] py-spy native stack of $pid"
        if [ -n "$spy" ]; then sudo -n "$spy" dump --native --pid "$pid" 2>&1; else echo "py-spy is not installed"; fi
        echo "[native] end"
      } 2>&1 | tee -a "native-$pid.txt" &
    done
    sleep 1
  done
}
watch_hangs &

while true; do
  echo "[mem] $(date +%T) $(free -m | awk '/Mem/{print "used " $3 " avail " $7}; /Swap/{print "swap " $3}' | tr '\n' ' ') $(ps -eo rss,args --sort=-rss | awk 'NR>1&&NR<6{printf "%dMB ", $1/1024}')"
  sleep 10
done
