/* Visor geográfico compartido por planificación y seguimiento. */
class MapaAyrni extends HTMLElement {
  connectedCallback() {
    const config = JSON.parse(this.dataset.config);
    this.setAttribute("role","region");
    this.setAttribute("aria-label",config.caption);
    this.viewer = L.map(this,{zoomControl:false,attributionControl:true,scrollWheelZoom:true,minZoom:8,maxZoom:19});
    this.viewer.attributionControl.setPrefix(false);
    const bounds = this.bounds(config.coverage);
    const route = config.line.length ? config.line : [config.a,config.b].filter(Boolean);
    this.viewer.fitBounds(route.length > 1 ? L.latLngBounds(route) : route.length ? L.latLngBounds(route).pad(.1) : [[-9.55,-77.56],[-9.47,-77.49]],{padding:[25,25],maxZoom:15});
    const zoom=L.control.zoom({zoomInTitle:"Acercar",zoomOutTitle:"Alejar"}).addTo(this.viewer);
    zoom.getContainer().setAttribute("lang","es");
    const layer=L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",{
      maxZoom:19, attribution:'© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
    });
    const caption=L.control({position:"bottomleft"});
    caption.onAdd=()=>{this.caption=L.DomUtil.create("span","geo-caption");this.caption.textContent=config.caption;return this.caption};
    caption.addTo(this.viewer);
    let failed=false;
    layer.on("loading",()=>{failed=false});
    layer.on("tileerror",()=>{failed=true;this.caption.textContent="Cartografía incompleta · comprueba la conexión"});
    layer.on("load",()=>{if(!failed)this.caption.textContent=config.caption});
    layer.addTo(this.viewer);
    this.overlays=L.layerGroup().addTo(this.viewer);
    this.paint(config);
    this.viewer.on("click",e=>this.onPoint?.([e.latlng.lat,e.latlng.lng]));
    this.observer=new ResizeObserver(()=>this.viewer?.invalidateSize({pan:false}));
    this.observer.observe(this);
  }
  bounds([west,east,south,north]) {return L.latLngBounds([south,west],[north,east])}
  pin(p,symbol,name,style) {
    return L.marker(p,{interactive:false,keyboard:false,title:name,icon:L.divIcon({
      className:"geo-pin "+style,html:symbol,iconSize:[26,26],iconAnchor:[13,13]
    })}).addTo(this.overlays);
  }
  paint({a,b,line=[],coverage,drone,routeState,delivery,radius}) {
    this.overlays.clearLayers();
    L.rectangle(this.bounds(coverage),{interactive:false,fill:false,color:"#18665e",weight:2,dashArray:"6 5"}).addTo(this.overlays);
    if(delivery)L.circle(delivery,{radius:radius||300,color:"#067369",fillColor:"#27bfae",fillOpacity:.21,dashArray:"5 4",weight:2,interactive:false}).addTo(this.overlays);
    const path=line.length?line:[a,b].filter(Boolean);
    if(path.length>1){
      L.polyline(path,{interactive:false,color:"white",weight:7}).addTo(this.overlays);
      L.polyline(path,{interactive:false,color:routeState==="Descartada"?"#a83230":routeState==="Precaución"?"#865319":"#106a63",weight:4,dashArray:!line.length||routeState==="Descartada"?"8 5":null}).addTo(this.overlays);
    }
    if(a)this.pin(a,"A","Origen","origin");
    if(b)this.pin(b,"B","Destino","destination");
    if(drone)this.aircraft=this.pin(drone,"✈","Dron simulado","aircraft");
  }
  disconnectedCallback(){this.observer?.disconnect();this.viewer?.remove();this.viewer=null}
}
customElements.define("mapa-ayrni",MapaAyrni);
