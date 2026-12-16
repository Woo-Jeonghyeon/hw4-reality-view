// Both maps are projected from the current pose. No earlier frame buffer is reused.
function makeContinuousSplats(drawFar=null) {
  const vertex = sceneVertex
    .replace("uniform vec3 eye;", "uniform vec3 previousEye; uniform mat3 previousAxes; uniform float roadOpacity; uniform vec3 eye;")
    .replace("if(pos.z>.16 && gl_VertexID>=newStart)col.a*=newOpacity;",
      "if(gl_VertexID>=newStart)col.a*=pos.z>.16?newOpacity:roadOpacity;")
    .replace("conic=vec3(yy", `
      // Integrate moving footprints along the apparent motion direction.
      // Keep sharp paint edges and preserve the integrated opacity.
      vec3 prior=previousAxes*(pos-previousEye);
      if(prior.z>.4){
        vec2 motion=focal*(p.xy/p.z-prior.xy/prior.z);
        float speed=length(motion);
        float fraction=clamp((speed-1.5)/max(speed,.001),0.,1.);
        float sigmaCap=mix(2.,1.8*(1.-.85*paint),ground);
        vec2 spread=motion*min(fraction/sqrt(48.),sigmaCap/max(speed,.001));
        float determinant=xx*yy-xy*xy;
        xx+=spread.x*spread.x; xy+=spread.x*spread.y; yy+=spread.y*spread.y;
        col.a*=sqrt(clamp(determinant/max(.00001,xx*yy-xy*xy),0.,1.));
      }
      conic=vec3(yy`);
  const points=program(vertex,frag);
  for(const name of ["keep","previousEye","previousAxes","preview","roadOpacity"])
    points[name]=gl.getUniformLocation(points.program,name);

  const combine=program(`#version 300 es
    void main(){
      vec2 corner=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
      gl_Position=vec4(2.*corner-1.,0.,1.);
    }`,`#version 300 es
    precision highp float;
    uniform sampler2D prior;
    uniform float weight;
    out vec4 color;
    void main(){color=vec4(texelFetch(prior,ivec2(gl_FragCoord.xy),0).rgb,weight);}`);
  const sampler=gl.getUniformLocation(combine.program,"prior");
  const weight=gl.getUniformLocation(combine.program,"weight");
  const texture=gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D,texture);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,W,H);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.NEAREST);
  // The viewer's opaque RGB drawing buffer cannot be copied to RGBA8 on ANGLE.
  // Draw the old map directly into the texture instead.
  const previousMap=gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER,previousMap);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,texture,0);
  if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)
    throw Error("The previous GS render target is incomplete");
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  return function draw(c,index){
    const start=Math.floor(index/9)*9;
    const age=(index-start)*playHz/sourceHz;
    const progress=start===0?1:Math.min(1,age/10);
    // Newly visible asphalt must catch up before the vehicle moves past it.
    const road=start===0?1:Math.min(1,(age+1)/4);
    const mix=progress*progress*(3-2*progress);
    const previous=camera(Math.max(0,index-sourceHz/playHz));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    const begin=()=>{
      if(drawFar)drawFar(c,index);
      gl.bindVertexArray(gsVAO);
      uniforms(points,c,index);
      gl.uniform1f(points.roadOpacity,road*road*(3-2*road));
      gl.uniform1i(points.preview,previewDraw);
      gl.uniform3fv(points.previousEye,previous.eye);
      gl.uniformMatrix3fv(points.previousAxes,false,previous.axes);
    };
    if(mix<1){
      if(mix>0){
        gl.bindFramebuffer(gl.FRAMEBUFFER,previousMap);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      begin();
      gl.uniform1f(points.newOpacity,0);
      gl.drawElements(gl.POINTS,drawCount,gl.UNSIGNED_INT,0);
      if(mix===0)return;
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D,texture);
    }
    begin();
    gl.uniform1f(points.newOpacity,1);
    gl.drawElements(gl.POINTS,drawCount,gl.UNSIGNED_INT,0);
    if(mix<1){
      gl.useProgram(combine.program);
      gl.uniform1i(sampler,0);
      gl.uniform1f(weight,1-mix);
      gl.bindVertexArray(null);
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
  };
}
