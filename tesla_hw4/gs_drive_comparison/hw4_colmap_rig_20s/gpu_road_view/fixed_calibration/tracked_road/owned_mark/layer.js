// Photographic road coordinates are fixed in the rig's COLMAP world frame.
async function makeOwnedMarkLayer(records=window.ownedMarkPatches) {
  const pass = program(`#version 300 es
    layout(location=0) in vec2 uv;
    uniform vec4 rect; uniform mat2 groundBasis;
    uniform vec3 eye;
    uniform mat3 axes;
    uniform vec2 resolution;
    uniform float focal;
    out vec2 src;
    void main(){
      vec3 p = axes*(vec3(rect.xy + groundBasis*(uv*rect.zw),0.)-eye);
      gl_Position = vec4(2.*focal*p.xy/resolution,p.z-.8,p.z);
      src = uv;
    }`, `#version 300 es
    precision highp float;
    uniform sampler2D observation, foreground;
    uniform vec2 panel;uniform float opacity;
    in vec2 src;
    out vec4 color;
    void main(){
      vec4 road=texture(observation,src);
      if(road.a<=0.) discard;
      ivec2 xy=ivec2((gl_FragCoord.xy-vec2(panel.x,0.))*panel.y);
      vec4 object=texelFetch(foreground,xy,0);
      color=vec4(object.rgb+road.rgb*(1.-object.a),road.a*opacity);
    }`);
  const patches = [];
  for (const p of records) {
    const image=new Image();
    image.src='data:image/png;base64,'+p.image;
    await image.decode();
    const texture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,image);
    for(const name of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D,name,gl.LINEAR);
    for(const name of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])
      gl.texParameteri(gl.TEXTURE_2D,name,gl.CLAMP_TO_EDGE);
    patches.push({texture,start:p.start,rect:p.rect,end:p.end??Infinity,basis:p.basis??[1,0,0,1]});
  }
  const loc=name=>gl.getUniformLocation(pass.program,name);
  const rect=loc('rect'),basis=loc('groundBasis'),opacity=loc('opacity'),panel=loc('panel');
  gl.useProgram(pass.program);
  gl.uniform1i(loc('observation'),0);
  gl.uniform1i(loc('foreground'),3);
  return function draw(c,index,offset,scale) {
    const source=drivePlayback.sourceSeq[playbackIndex(index)];
    uniforms(pass,c);
    gl.uniform2f(panel,offset,scale);
    gl.bindVertexArray(photoVAO);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE0);
    for (const p of patches) {
      if(source<p.start || source>=p.end) continue;
      gl.uniform1f(opacity,Number.isFinite(p.end)?Math.min(1,(source-p.start+1)/3,(p.end-source)/3):1);
      gl.uniformMatrix2fv(basis,false,p.basis);
      gl.uniform4fv(rect,p.rect);
      gl.bindTexture(gl.TEXTURE_2D,p.texture);
      gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
    }
  };
}
