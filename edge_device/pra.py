r,c=[2,2]
a=[1,2]
b=[3,4]
r1=[[0]*c]*r
for i in range(r):
    for j in range(c):
        for k in range(r):
            r1[i][j]+=a[i][k]*b[k][j]
print(r1)