function clearFieldError(el){
  if(!el?.id)return;
  document.getElementById(el.id+"-error")?.remove();
  el.removeAttribute("aria-invalid");
  const ids=(el.getAttribute("aria-describedby")||"").split(" ").filter(id=>id && id!==el.id+"-error");
  if(ids.length)el.setAttribute("aria-describedby",ids.join(" "));else el.removeAttribute("aria-describedby");
}
function fieldError(key,message,focus=true){
  const el=document.getElementById(key);
  if(!el)return;
  clearFieldError(el);
  const note=document.createElement("p");
  note.className="field-error";note.id=key+"-error";note.textContent=message;
  (el.closest("label")||el).after(note);
  el.setAttribute("aria-invalid","true");
  el.setAttribute("aria-describedby",[el.getAttribute("aria-describedby"),note.id].filter(Boolean).join(" "));
  if(focus){el.closest("details")?.setAttribute("open","");el.focus();el.scrollIntoView({block:"center"})}
}
function rejectField(key,message){fieldError(key,message);throw Object.assign(new Error(message),{field:key})}
document.addEventListener("input",e=>clearFieldError(e.target));
document.addEventListener("change",e=>clearFieldError(e.target));
document.addEventListener("invalid",e=>{
  const el=e.target;
  const name=el.labels?.[0]?.firstChild?.textContent?.trim()||"este campo";
  const msg=el.validity.valueMissing?"Completa "+name+".":el.type==="date"&&el.validity.rangeUnderflow?"Selecciona hoy o una fecha posterior en Lima.":el.type==="time"&&el.validity.rangeUnderflow?"Para hoy elige una hora posterior a la actual en Lima.":el.validity.rangeOverflow||el.validity.rangeUnderflow?"Introduce un valor entre "+el.min+" y "+el.max+".":el.validationMessage;
  fieldError(el.id,msg,false);
},true);
function checkRoute(points,coverage,optionalOrigin=false){
  for(const key of ["a","b"]){
    const p=points[key],name=key==="a"?"origen A":"destino B";
    if(!p && key==="a" && optionalOrigin)continue;
    if(!p)rejectField("set"+key,"Marca el "+name+" en el mapa o introduce sus coordenadas.");
    if(p[0]<coverage[2]||p[0]>coverage[3]||p[1]<coverage[0]||p[1]>coverage[1])rejectField("set"+key,"El "+name+" queda fuera de la cobertura. Elige otro punto dentro del marco.");
  }
  if(points.a && distanceKm(points.a,points.b)<.1)rejectField("setb","El destino debe estar al menos a 100 metros del origen.");
}
function distanceKm(a,b){return Math.hypot((a[0]-b[0])*111.195,(a[1]-b[1])*111.195*Math.cos((a[0]+b[0])*Math.PI/360))}
function fleetEstimate(mass,a,b){
  const km=a&&b?2*distanceKm(a,b):null;
  const fleet=Object.entries(state.drone).map(([id,d])=>{
    const payload=d.maximo-d.vacio-d.embalaje;
    const minutes=d.autonomia*(d.salud/100)*.8/Math.pow(1+(mass+d.embalaje)/d.vacio,1.5)-2;
    return {id,d,payload,range:Math.max(0,minutes)*60*d.velocidad/1000};
  });
  const capable=fleet.filter(v=>mass<=v.payload+1e-9);
  const ranked=capable.filter(v=>km===null||km<=v.range).sort((a,b)=>(a.id==="m350"?-1:b.id==="m350"?1:a.payload-b.payload));
  return {km,choice:ranked[0],maxPayload:Math.max(...fleet.map(v=>v.payload)),maxRange:Math.max(0,...capable.map(v=>v.range)),heavy:!capable.length};
}
function showEstimate(points){
  const box=$("estimatedDrone"),raw=val("kg"),mass=Number(raw);
  if(!raw||!Number.isFinite(mass)||mass<0){box.textContent="Introduce el peso para consultar la flota.";return}
  const x=fleetEstimate(mass,points.a,points.b),c=x.choice;
  box.className=c?"good":"warn";
  box.innerHTML=c?`<strong>Dron sugerido · ${esc(c.d.nombre)}</strong><br>Carga útil máxima con este embalaje: ${c.payload.toFixed(2)} kg. ${x.km===null?"Marca A y B para estimar la distancia.":`Ida y vuelta directa: ${x.km.toFixed(1)} km. Alcance preliminar con esta carga: ${c.range.toFixed(1)} km.`}`:
    x.heavy?`<strong>La carga supera la capacidad de toda la flota.</strong> Máximo disponible: ${x.maxPayload.toFixed(2)} kg. Revisa el peso o solicita otro equipo.`:
    `<strong>Ningún dron con capacidad para esta carga alcanza la distancia estimada.</strong> Se necesitan al menos ${x.km.toFixed(1)} km; el mayor alcance preliminar es ${x.maxRange.toFixed(1)} km.`;
}
function historyEntries(entries=[]){
 if(!entries.length)return "<p>Aquí aparecerá cada cálculo de ruta.</p>";
 return entries.slice().reverse().map(e=>`<details><summary>${esc(e.hora)} h · ${esc(e.dron)} · ${e.resultado.viable?"Recomendada: "+esc(e.resultado.ruta):"Sin ruta viable"}</summary><p>Evaluación del ${new Date(e.fecha*1000).toLocaleString("es-PE",{timeZone:"America/Lima"})} · ${esc(e.modelo)} · ${e.peso} kg · reserva mínima ${e.reserva} %.</p><p>A ${coordText(e.a)} → B ${coordText(e.b)}</p>${summaryPlan(e.resultado)}</details>`).join("");
}
const themeSwitch=document.getElementById("themeSwitch");
function applyTheme(mode){
  document.documentElement.dataset.theme=mode;
  themeSwitch.textContent=mode==="dark"?"☀":"☾";
  themeSwitch.setAttribute("aria-label",mode==="dark"?"Activar modo claro":"Activar modo oscuro");
  themeSwitch.title=themeSwitch.getAttribute("aria-label");
}
applyTheme(localStorage.getItem("ayrni-theme")||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light"));
themeSwitch.onclick=()=>{const mode=document.documentElement.dataset.theme==="dark"?"light":"dark";applyTheme(mode);localStorage.setItem("ayrni-theme",mode)};
function limaStamp(offsetMinutes=0){
  return new Date(Date.now()+clockOffset+(offsetMinutes-300)*60000).toISOString().slice(0,16);
}
function departureFields(d){
  const dated=d.fecha!==null&&d.fecha!==undefined;
  const limit=state.pronostico?.hasta;
  const horizon=limit?new Date(Date.UTC(+limit.slice(0,4),+limit.slice(4,6)-1,+limit.slice(6,8),+limit.slice(8,10))-5*3600000).toISOString().slice(0,16).replace("T"," "):"pendiente";
  return (dated?field("fecha","Fecha de salida · Lima","date",d.fecha,`required min="${limaStamp().slice(0,10)}"`):"")+
    field("hora",dated?"Hora de salida · Lima":"Hora · archivo del 18/02/2024","time",d.hora,"required")+(dated?`<small>Pronóstico disponible hasta ${esc(horizon)} (Lima). El regreso también requiere cobertura.</small>`:"");
}
function refreshTimeLimit(){
  if(!$("fecha")||!$("hora"))return;
  const next=limaStamp(1);
  $("hora").min=val("fecha")===next.slice(0,10)?next.slice(11):"";
}
function checkDeparture(){
  if(!$("fecha"))return;
  const today=limaStamp(),day=val("fecha");
  if(!day||day<today.slice(0,10))rejectField("fecha","Selecciona hoy o una fecha posterior en Lima.");
  if(!val("hora")||day+"T"+val("hora")<=today)rejectField("hora","La salida ya pasó. Elige una hora posterior a la actual en Lima.");
}
function forecastPanel(wx,route=""){
  if(!wx)return "";
  return `<section class="wx-panel"><h3>Pronóstico · ${esc(route)}</h3><p>${esc(wx.fecha)} · ${esc(wx.hora)} Lima · celdas de ${wx.resolucion_km} km · datos horarios${wx.limite_viento?" · límite del dron "+wx.limite_viento+" m/s":""}</p>
  <div class="wx-stops">${wx.muestras.map(v=>`<div><b>${esc(v.lugar)}</b><strong>${v.viento} m/s</strong><small>Viento · ${v.temperatura} °C · HR ${v.humedad} %</small><small>${coordText(v.coord)}</small></div>`).join("")}</div>
  <small>${wx.actual?"GFS de Open-Meteo descargado "+esc(new Date(wx.descarga).toLocaleString("es-PE",{timeZone:"America/Lima"}))+". Interpolación entre celdas y horas para evaluar el vuelo.":"Reproducción de la jornada histórica."}</small></section>`;
}

