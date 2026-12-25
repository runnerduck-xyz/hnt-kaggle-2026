"""Scratch-only driver: replay one stage-6 member exactly as grouped_03/train.py __main__ does (same CUDA stream setup), then its clip head."""
import sys
sys.path.insert(0, 'grouped_03')
import train as T
import torch
arm, f, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T.log(torch.cuda.get_device_name(), torch.__version__)
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    T.run(arm, f, seed)
torch.cuda.synchronize()
if arm != 'cnn' and '--clip' in sys.argv:
    from category import process
    process(arm, f, seed)
T.log('replay done', arm, f, seed)
