// Extra, untrained Gaussian samples for the far field. The measured depths in
// the three atlases are Z in the recording camera, not Euclidean ranges.
// Values 0 and 255 represent missing depth and sky respectively.
async function makeDistantStatic(atlasOverride){
  const batches=[],counts={};
  for(const name of ["left_pillar","right_pillar","front"]){
    if(!atlasOverride)await script("fixed_calibration/"+name+"_background.js");
    const a=(atlasOverride||window.cameraBackgrounds)[name];
    const zipped=Uint8Array.from(atob(a.packed),c=>c.charCodeAt(0));
    const rgba=new Uint8Array(await new Response(new Blob([zipped]).stream()
      .pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    if(rgba.length!==a.count*a.width*a.height*4)throw Error("Unexpected depth atlas size");
    counts[name]=0;
    for(let j=0;j<a.count;j++){
      const [eye,r]=a.poses[j],scale=a.size[0]/a.width/a.focal;
      const buffer=new Float32Array(a.width*a.height*13);
      let n=0;
      for(let y=0;y<a.height;y++)for(let x=0;x<a.width;x++){
        const i=4*((j*a.height+y)*a.width+x),label=rgba[i+3];
        if(label===0||label===255)continue;
        const z=a.bins[label-1];
        if(z<35)continue;
        const u=((x+.5)*a.size[0]/a.width-.5-a.center[0])/a.focal;
        const v=((y+.5)*a.size[1]/a.height-.5-a.center[1])/a.focal;
        const height=eye[2]+z*(u*r[6]+v*r[7]+r[8]);
        if(height<.5 || height>45)continue;
        const width=.84*scale*z;
        for(let h=0;h<3;h++){
          const k=3*h;
          buffer[n+h]=eye[h]+z*(u*r[k]+v*r[k+1]+r[k+2]);
          buffer[n+h+3]=width*r[k];buffer[n+h+6]=width*r[k+1];
          buffer[n+h+9]=rgba[i+h]/255;
        }
        buffer[n+12]=.69;n+=13;
      }
      if(n>0){
        batches.push({seq:a.first+j*a.step,pts:buffer.slice(0,n),count:n/13});
        counts[name]+=n/13;
      }
    }
  }
  batches.sort((a,b)=>a.seq-b.seq);
  const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  const vbo=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,vbo);
  gl.bufferData(gl.ARRAY_BUFFER,batches.reduce((n,b)=>n+b.pts.byteLength,0),gl.STATIC_DRAW);
  let first=0;
  for(const b of batches){
    b.first=first;gl.bufferSubData(gl.ARRAY_BUFFER,first*52,b.pts);first+=b.count;delete b.pts;
  }
  for(let i=0;i<4;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,i===3?4:3,gl.FLOAT,false,52,12*i);}
  const shader=vert.replace("uniform vec3 eye;","uniform float age;uniform vec3 eye;")
    .replace("col=color;",`col=color;
      float depthWeight=smoothstep(25.,43.,p.z);
      float life=1.-smoothstep(.35,1.2,age);
      col.a*=depthWeight*life*smoothstep(0.,.17,age);`);
  const pass=program(shader,frag),age=gl.getUniformLocation(pass.program,"age");
  const draw=(c,index)=>{
    const seq=drivePlayback.sourceSeq[playbackIndex(index)];
    gl.bindVertexArray(vao);uniforms(pass,c,index);
    for(const b of batches){
      if(b.seq>seq)break;
      if(seq-b.seq>=44)continue;
      gl.uniform1f(age,(seq-b.seq)/36);
      gl.drawArrays(gl.POINTS,b.first,b.count);
    }
  };
  draw.counts=counts;
  return draw;
}
