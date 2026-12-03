w1,w2 = 1,1
bias = -1 
def step(z):
    return 0 if z<0 else 1 
def perceptronOR(x1,x2):
    z =  w1*x1+ w2*x2 +bias
    return step(z)
def perceptronAND(x1,x2):
    bias = -1
    z = ((w1*x1) * (w2*x2)) + bias 
    return 0 if z<0 else 1
def main():
    for x1 in (0,1):
        for x2 in (0,1):
            OR = perceptronOR(x1,x2)
            AND = perceptronAND(x1,x2)
            print(f"{x1} {x2} {AND}")
if __name__ =="__main__":
    main()
