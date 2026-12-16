const vert=`#version 300 es
layout(location=0) in vec3 pos; layout(location=1) in vec3 a; layout(location=2) in vec3 b; layout(location=3) in vec4 color;
uniform vec3 eye;uniform mat3 axes;uniform vec2 resolution;uniform float focal;
out vec4 col;out vec3 conic;out float dia;
vec2 jac(vec3 v,vec3 p){return focal*(v.xy-p.xy*v.z/p.z)/p.z;}
void main(){
 vec3 p=axes*(pos-eye);col=color;
 if(p.z<0.4){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=1.;conic=vec3(1.,0.,1.);dia=1.;return;}
 vec2 u=jac(axes*a,p),v=jac(axes*b,p);
 vec3 normal=cross(a,b);
 vec2 h=jac(axes*(normal/max(1.e-8,length(normal))*.16*min(length(a),length(b))),p);
 float xx=dot(vec3(u.x,v.x,h.x),vec3(u.x,v.x,h.x))+.36;
 float yy=dot(vec3(u.y,v.y,h.y),vec3(u.y,v.y,h.y))+.36;
 float xy=u.x*u.y+v.x*v.y+h.x*h.y;
 // Modestly widen undersampled road splats along their short screen axis.
 // Leave high-luminance and yellow paint footprints close to the measured edge.
 float ground=1.-smoothstep(.07,.18,abs(pos.z));
 float luma=dot(color.rgb,vec3(.299,.587,.114));
 float paint=max(smoothstep(.035,.09,.5*(color.r+color.g)-color.b),smoothstep(.53,.70,luma));
 float halfTrace=.5*(xx+yy);
 float gap=sqrt(.25*(xx-yy)*(xx-yy)+xy*xy);
 float minor=max(.0,halfTrace-gap);
 float variance=ground*(1.-.85*paint)*max(0.,2.2*resolution.y/648.-minor);
 xx+=variance;yy+=variance;
 conic=vec3(yy,-xy,xx)/max(.01,xx*yy-xy*xy);
 dia=clamp(5.6*sqrt(.5*(xx+yy+sqrt((xx-yy)*(xx-yy)+4.*xy*xy))),2.,110.);
 gl_PointSize=dia; gl_Position=vec4(2.*focal*p.xy/resolution,0.,p.z);
}`;
const frag=`#version 300 es
precision highp float;in vec4 col;in vec3 conic;in float dia;out vec4 outColor;
void main(){vec2 q=(gl_PointCoord-.5)*dia;q.y=-q.y;float k=q.x*q.x*conic.x+2.*q.x*q.y*conic.y+q.y*q.y*conic.z;if(k>8.)discard;outColor=vec4(col.rgb,col.a*exp(-.5*k));}`;

const sortSource="\nlet xyz;\nonmessage=({data:m})=>{\n if(m.xyz){xyz=m.xyz; return;}\n const bins=new Uint32Array(8192), n=m.n, depths=new Uint16Array(n);\n for(let i=0,j=0;i<m.n;i++,j++){\n  const k=3*i,z=xyz[k]*m.dir[0]+xyz[k+1]*m.dir[1]+xyz[k+2]*m.dir[2]-m.offset;\n  const bin=Math.min(8191,Math.max(0,Math.floor(z*60)));\n  depths[j]=bin;bins[bin]++;\n }\n let sum=0;for(let b=8191;b>=0;b--){const count=bins[b];bins[b]=sum;sum+=count;}\n const order=new Uint32Array(n);\n for(let j=0;j<n;j++)order[bins[depths[j]]++]=j;\n postMessage({order},[order.buffer]);\n};\n";
