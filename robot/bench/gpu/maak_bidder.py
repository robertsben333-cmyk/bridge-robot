"""Windows: npz -> bidder.onnx (float32 en float16) en snelheid op DirectML"""
import numpy as np, onnx, time, onnxruntime as ort, os
from onnx import helper as H, numpy_helper as N, TensorProto as TP
D=os.path.dirname(os.path.abspath(__file__)); z=np.load(D+'/bidder.npz'); ks=[k for k in z.files if k not in 'x y eps'.split()]; ls=sorted({(int(k.split('_')[0]),k.split('_')[1]) for k in ks})
def bouw(dt,pad):
    I=[];nd=[]; c=lambda n,a:(I.append(N.from_array(np.asarray(a).astype(dt) if np.asarray(a).dtype.kind=='f' else np.asarray(a),n)),n)[1]; E=TP.FLOAT if dt==np.float32 else TP.FLOAT16
    nd.append(H.make_node('Cast',['x'],['x0'],to=E)); nd.append(H.make_node('Transpose',['x0'],['h'],perm=[1,0,2])); cur='h'; c('ax',np.array([1],np.int64))
    for i,n in ls:
        w=[z[f'{i}_{n}_{j}'] for j in range(sum(k.startswith(f'{i}_{n}_') for k in ks))]
        if n=='LSTM':
            u=w[1].shape[0]; o=lambda a:np.concatenate([a[...,0:u],a[...,3*u:],a[...,u:2*u],a[...,2*u:3*u]],-1)
            W=c(f'W{i}',o(w[0]).T[None]); R=c(f'R{i}',o(w[1]).T[None]); B=c(f'B{i}',np.concatenate([o(w[2]),np.zeros(4*u)])[None].astype('f')); nd.append(H.make_node('LSTM',[cur,W,R,B],[f'l{i}'],hidden_size=u)); nd.append(H.make_node('Squeeze',[f'l{i}','ax'],[f's{i}'])); cur=f's{i}'
        elif n=='BatchNormalization':
            g=w[0]/np.sqrt(w[3]+z['eps']); nd.append(H.make_node('Mul',[cur,c(f'g{i}',g)],[f'm{i}'])); nd.append(H.make_node('Add',[f'm{i}',c(f'a{i}',w[1]-w[2]*g)],[f'b{i}'])); cur=f'b{i}'
        else: nd.append(H.make_node('MatMul',[cur,c('K',w[0])],['k'])); nd.append(H.make_node('Add',['k',c('kb',w[1])],['kk'])); cur='kk'
    nd+=[H.make_node('Softmax',[cur],['p'],axis=-1),H.make_node('Transpose',['p'],['p2'],perm=[1,0,2]),H.make_node('Cast',['p2'],['y'],to=TP.FLOAT)]
    m=H.make_model(H.make_graph(nd,'b',[H.make_tensor_value_info('x',TP.FLOAT,['n','t',z['x'].shape[-1]])],[H.make_tensor_value_info('y',TP.FLOAT,['n','t',40])],I),opset_imports=[H.make_opsetid('',17)]); m.ir_version=9; onnx.save(m,pad)
for dt,nm in ((np.float32,'bidder32'),(np.float16,'bidder16')):
    p=f'{D}/{nm}.onnx'; bouw(dt,p)
    for ep in ('DmlExecutionProvider','CPUExecutionProvider'):
        so=ort.SessionOptions(); so.enable_mem_pattern=False
        try:
            s=ort.InferenceSession(p,so,providers=[ep]); x=z['x']; s.run(None,{'x':x}); t=time.time(); 
            for _ in range(5): y=s.run(None,{'x':x})[0]
            print(nm,ep,s.get_providers()[0],round((time.time()-t)/5*1000,1),'ms verschil',np.abs(y-z['y']).max())
        except Exception as e: print(nm,ep,repr(e)[:300])
