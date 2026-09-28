# Sourced by the GPU job scripts right after the environment: make sure this node's GPU works.
# A node with a broken driver fails a task in seconds and is then free for the next one, so a single
# bad node can drain a whole array. On failure: log the node (resubmit_failed.sh excludes every node
# that printed this line), hold the node for BAD_NODE_HOLD seconds so it can't take more tasks
# meanwhile, then fail.
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "GPU UNAVAILABLE on $(hostname): nvidia-smi failed; holding the node ${BAD_NODE_HOLD:-900}s, then failing"
  sleep "${BAD_NODE_HOLD:-900}"
  exit 3
fi
