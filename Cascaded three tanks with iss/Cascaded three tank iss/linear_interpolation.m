function y=linear_interpolation(x,xmin,xmax,ymin,ymax)

y=ymin + ((x-xmin)*(ymax-ymin))/(xmax-xmin) ;

