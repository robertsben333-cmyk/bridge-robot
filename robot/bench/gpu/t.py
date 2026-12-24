import numpy as np,onnxruntime as ort,time
z=np.load('bench/gpu/bidder.npz'); so=ort.SessionOptions(); so.intra_op_num_threads=1
s=ort.InferenceSession('bench/gpu/bidder32.onnx',so,providers=['CPUExecutionProvider']); s.run(None,{'x':z['x']}); t=time.time(); [s.run(None,{'x':z['x']}) for _ in range(5)]; print('ort 1 thread',(time.time()-t)/5)
