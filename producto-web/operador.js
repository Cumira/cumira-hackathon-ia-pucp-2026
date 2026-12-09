const form=el('specForm');
const numbers=[['velocidad','Crucero (m/s)',8],['viento','Viento límite (m/s)',12],['techo','Techo (m s. n. m.)',5000],['energia','Energía nominal (Wh)',526.4],['vacio','Masa con batería (kg)',6.47],['maximo','Masa límite del perfil (kg)',7.4],['autonomia','Autonomía nominal (min)',55]];
for(const [name,title,initial] of numbers){
 const label=document.createElement('label'),input=document.createElement('input');
 label.textContent=title;input.name=name;input.type='number';input.step='any';input.min='.01';input.value=initial;input.required=true;
 label.append(input);el('specFields').append(label);
}
const query=new URLSearchParams(location.search);
for(const field of form.elements){if(field.name && query.has(field.name))field.value=query.get(field.name)}
function configure(){
 for(const [key,,value] of numbers){const input=form.elements[key];input.readOnly=el('equipo').value==='Comercial';if(input.readOnly)input.value=value;}
 for(const option of form.elements.escenario.options)option.disabled=form.elements.modo.value==='actual' && ['Frío y viento','Viento del oeste'].includes(option.value);if(form.elements.escenario.selectedOptions[0]?.disabled)form.elements.escenario.value='Modelo mock 3 km';
 el('specs').open=el('equipo').value!=='Comercial';
}
el('equipo').onchange=configure;form.elements.modo.onchange=configure;configure();
document.querySelector('nav a').onclick=()=>el('planner').open=true;
const stateKey='marcac-bitacora-v1';
let photo=null;
function notices(){
 const geo=selected.geometria||geometry[active];
 const coords=geo.coords;
 let distance=Infinity;
 const meters=p=>[(p[1]+77.59839)*109650,(p[0]+9.34744)*111195];
 for(let i=1;i<coords.length;i++){
  const [x,y]=meters(coords[i-1]),[a,b]=meters(coords[i]),dx=a-x,dy=b-y;
  const t=Math.min(1,Math.max(0,(-x*dx-y*dy)/(dx*dx+dy*dy||1)));
  distance=Math.min(distance,Math.hypot(x+t*dx,y+t*dy)/1000);
 }
 el('airfield').textContent='Aeródromo de referencia: Anta (SPHZ). '+(Number.isFinite(distance)?'Distancia mínima aproximada del trazado al punto de referencia: '+metric(distance,'km')+'.':'Trazado sin geometría disponible.');
}
let signature='';
function changed(){
 const id=[selected.fuente,selected.perfil,selected.corredor,selected.lima].join('|');
 if(id!==signature){
  for(const key of ['aip','kitOk','ack'])el(key).checked=false;
  el('permiso').selectedIndex=0;el('referencia').value='';el('flightMsg').textContent='';
  signature=id;
 }
 notices();
}
document.addEventListener('mision-cambiada',changed);changed();
el('foto').onchange=async()=>{
 photo=null;el('ocr').disabled=true;el('thumb').hidden=true;el('ocrText').value='';
 const f=el('foto').files[0];if(!f)return;
 try{
  if(f.size>2000000 || !['image/png','image/jpeg','image/webp'].includes(f.type))throw Error('Use JPEG, PNG o WebP de hasta 2 MB.');
  const bitmap=await createImageBitmap(f),canvas=document.createElement('canvas'),ratio=Math.min(1,400/Math.max(bitmap.width,bitmap.height));
  canvas.width=Math.max(1,Math.round(bitmap.width*ratio));canvas.height=Math.max(1,Math.round(bitmap.height*ratio));canvas.getContext('2d').drawImage(bitmap,0,0,canvas.width,canvas.height);bitmap.close();
  photo={nombre:f.name,imagen:canvas.toDataURL('image/jpeg',.7)};el('thumb').src=photo.imagen;el('thumb').hidden=false;el('adjunto').textContent=f.name;el('ocr').disabled=location.protocol==='file:';
 }catch(e){el('adjunto').textContent=e.message;}
};
el('ocr').onclick=async()=>{
 const file=el('foto').files[0];if(!file)return;
 el('ocr').disabled=true;el('adjunto').textContent='Leyendo la imagen…';
 try{const response=await fetch('/ocr',{method:'POST',body:file});const result=await response.json();if(!response.ok)throw Error(result.error);el('ocrText').value=result.texto;el('adjunto').textContent='Lectura terminada. Revisa el texto antes de registrarlo.'}
 catch(e){el('adjunto').textContent=e.message}finally{el('ocr').disabled=false}
};
function records(){return JSON.parse(localStorage.getItem(stateKey)||'[]')}
function save(items){localStorage.setItem(stateKey,JSON.stringify(items));historyView()}
const flow=['Visto bueno simulado','Ida simulada','Entrega simulada','Retorno simulado','Finalizada'];
function historyView(){
 const area=el('historyRows');area.replaceChildren();let list;
 try{list=records()}catch{area.textContent='Bitácora local no disponible.';return}
 if(!list.length){area.textContent='Todavía no hay misiones registradas.';return}
 for(const r of list.slice().reverse()){
  const entry=document.createElement('div');entry.className='logrow';
  const title=document.createElement('strong');title.textContent=r.tipo+' · '+r.sitios.join(' → ')+' · '+r.estado;
  const info=document.createElement('p');info.textContent=r.contenido+' · '+r.dron+' · '+r.hora+' · '+r.corredor;
  const details=document.createElement('details'),summary=document.createElement('summary');summary.textContent='Ver registro y eventos';details.append(summary);
  const evidence=document.createElement('p');evidence.textContent=[r.resultado,r.permiso,r.ref,r.texto].filter(Boolean).join(' · ');details.append(evidence);
  if(r.foto){const img=document.createElement('img');img.src=r.foto.imagen;img.alt=r.foto.nombre;img.width=150;details.append(img)}
  for(const e of r.eventos){const p=document.createElement('p');p.textContent=e.estado+' · '+new Date(e.fecha).toLocaleString('es-PE',{timeZone:'America/Lima'});details.append(p)}
  entry.append(title,info,details);
  const step=flow.indexOf(r.estado);
  if(step>=0 && step<flow.length-1){const b=document.createElement('button');b.type='button';b.textContent='Registrar '+flow[step+1].toLowerCase();b.onclick=()=>{try{const items=records(),item=items.find(i=>i.id===r.id);if(item.estado!==r.estado){historyView();return}item.estado=flow[step+1];item.eventos.push({fecha:new Date().toISOString(),estado:item.estado});save(items)}catch(e){el('flightMsg').textContent='No se pudo guardar: '+e.message}};entry.append(b)}
  area.append(entry);
 }}
function register(approve){
 try{
 const cargo=el('contenido').value.trim(),ref=el('referencia').value.trim();
 if(!cargo)throw Error('Describe el contenido antes de registrar la misión.');
 if(approve){
  if(!(selected.estado in ranks))throw Error('La evaluación meteorológica o energética descarta esta salida.');
  if(el('permiso').value!=='Conforme en el ejercicio'||!ref)throw Error('Registra una coordinación simulada conforme y su referencia.');
  if(!['aip','kitOk','ack'].every(id=>el(id).checked))throw Error('Completa las tres verificaciones previas.');
 }
 const estado=approve?flow[0]:'Evaluación registrada',now=new Date().toISOString();
 const registro={id:crypto.randomUUID(),tipo:el('tipo').value,contenido:cargo,sitios:siteNames,
   hora:selected.lima,corredor:active,dron:selected.perfil,ficha:config.specs,fuente:selected.fuente,
   resultado:selected.estado+' · '+selected.motivo,reserva:selected.reserva_pct,permiso:el('permiso').value,ref,
   controles:Object.fromEntries(['aip','kitOk','ack'].map(k=>[k,el(k).checked])),espacio:el('airfield').textContent,
   foto:photo,texto:el('ocrText').value,estado,eventos:[{fecha:now,estado}]};
 save([...records(),registro]);el('flightMsg').textContent=estado+' · añadido a la bitácora de este navegador.';
 }catch(e){el('flightMsg').textContent=e.message}
}
el('record').onclick=()=>register(false);el('approve').onclick=()=>register(true);window.addEventListener('storage',historyView);historyView();

el('tipo').onchange=()=>{const kits={'Traslado sanitario':'Kit sanitario de demostración','Emergencia':'Kit urgente de demostración','Rescate simulado':'Radio y manta térmica de demostración'};el('contenido').value=kits[el('tipo').value];el('kitOk').checked=false;el('ack').checked=false};

