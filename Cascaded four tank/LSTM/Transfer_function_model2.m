A_mat =[-0.1109         0    0.1125         0
         0   -0.1615         0    0.0879
         0         0   -0.1125         0
         0         0         0   -0.0879] ;


B_mat =[ 0.0043         0
             0       0.0074
             0       0.0203
             0.0218         0] ;


C_mat =[1     0     0     0
         0     1     0     0] ;


D_mat =[0     0
        0     0];

z=tzero(A_mat,B_mat,C_mat,D_mat) 
Gss=ss(A_mat,B_mat,C_mat,D_mat)
Gtf=tf(Gss)

