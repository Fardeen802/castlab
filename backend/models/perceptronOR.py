# implementing the OR with the Perceptron
DATA = [((0,0),0),((0,1),1),((1,0),1),((1,1),1)]
def step(z):
    return 1 if z>0 else 0
def predict(x,w,b):
    z = w[0]*x[0] + w[1]*x[1] +b 
    return step(z)
def train(data,lr=1,max_epoches=20):
    w=[0.0,0.0] 
    b=0
    for epoch in range(max_epoches):
        mistakes = 0
        for x,t in data:
            y = predict(x,w,b)
            error = t-y 
            if error!=0:
                w[0] = lr*error *x[0]
                w[1] += lr*error*x[1]
                b +=lr*error 
                mistakes+=1
        print(f"Epoch:{epoch}: Mistakes={mistakes} w ={w} b={b}" )
        if mistakes == 0:
            break
        return w,b 
def test(data,w,b):
    for x,t  in data:
        print(f"{x[0]} | {x[1]} | {t} | {predict(x,w,b)}")
def main():
    w,b =train(DATA)
    print(f"\n Learned weights : {w} ")
    test(DATA,w,b)
if __name__ =="__main__":
        main()

    
        