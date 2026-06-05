import torch as tr
import torch.nn.functional as fun
import random as rn
with open ('car_brand_datasets.txt','r') as filo:
    reads=filo.read().splitlines()
Sreads=sorted(list(set(''.join(reads))))
stoi={k:v for v,k in enumerate(Sreads)}
stoi['<S>']=len(stoi)
stoi['<E>']=len(stoi)
itos={k:v for v,k in stoi.items()}
border=5
def dataset(file):
    rn.seed(87)
    rn.shuffle(file)
    x,y=[],[]
    for a in file:
        context=[stoi['<S>']]*border
        for i in a:
            iy=stoi[i]
            x.append(context)
            y.append(iy)
            context=context[1:]+[iy]
        iy=stoi['<E>']
        x.append(context)
        y.append(iy)
        context=context[1:]+[iy]
    return tr.tensor(x),tr.tensor(y)
    
n1=int(0.8*len(reads))
n2=int(0.9*len(reads))
xtrain,ytrain=dataset(reads[:n1])
xtest,ytest=dataset(reads[n1:n2])
xtest2,ytest2=dataset(reads[n2:])
dimension=15
C=tr.randn(len(stoi),dimension)
total_inps=dimension*border
neurons=165
w1=tr.randn(total_inps,neurons)
b1=tr.randn(neurons)
w2=tr.randn(neurons,len(stoi))
b2=tr.randn(len(stoi))

parameters=[C,w1,b1,w2,b2]
for p in parameters:
    p.requires_grad=True
#first training
for i in range (4000):
    minibatch=tr.randint(0,xtrain.shape[0],(32,))
    enc=C[xtrain[minibatch]]
    sm=tr.tanh(enc.view(-1,total_inps)@w1+b1)
    logits=sm@w2 + b2

    loss=fun.cross_entropy(logits,ytrain[minibatch])
    for p in parameters:
        p.grad=None
    loss.backward()
    for p in parameters:
        p.data+=-0.21*p.grad
    
#first validating test
for i in range (5):
    minibatch=tr.randint(0,xtest.shape[0],(32,))
    enc2=C[xtest[minibatch]]
    sm2=tr.tanh(enc2.view(-1,total_inps)@w1+b1)
    logits=sm2@w2 + b2
    loss=fun.cross_entropy(logits,ytest[minibatch])
    print(loss.item(), "for test")

#second traning
for i in range(1000):
    minibatch = tr.randint(0,xtrain.shape[0],(32,))
    enc3=C[xtrain[minibatch]]
    sm3=tr.tanh(enc3.view(-1,total_inps)@w1+b1)
    logits=sm3@w2+b2
    cont=logits.exp()
    loss=fun.cross_entropy(logits,ytrain[minibatch])
    for p in parameters:
        p.grad=None
    loss.backward()
    for p in parameters:
        p.data+= -0.0021*p.grad
    print(loss.item())

# final test
for i in range (5):
    minibatch=tr.randint(0,xtest2.shape[0],(32,))
    enc2=C[xtest2[minibatch]]
    sm2=tr.tanh(enc2.view(-1,total_inps)@w1+b1)
    logits=sm2@w2 + b2
    loss=fun.cross_entropy(logits,ytest2[minibatch])
    print(loss.item(), "for test")

#Generation
for i in range(20):
    gen=[]
    context=[stoi['<S>']]*border
    while True:
        con=tr.tensor(context)
        encpre=C[con]
        smpre=tr.tanh(encpre.view(-1,total_inps)@w1+b1)
        logits=smpre@w2 + b2
        mixs=fun.softmax(logits,dim=1)
        con=tr.multinomial(mixs,num_samples=1).item()
        context=context[1:]+[con]
        if con==stoi['<E>']:
            break
        gen.append(itos[con])
    print(" THE PREDICTED CAR NAME  ------->",''.join(gen))
