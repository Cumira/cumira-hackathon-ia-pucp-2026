"""Coordinación de la demostración AYRNI. Reloj de vuelo acelerado en servidor."""
import base64
import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import cumira
from datos import static_grid, mock_fields, window, FORMAT
from simular import mission, interpolate, corridors, METRES_PER_DEGREE
from rutas import astar

AREA = [-78.03,-77.11,-10.26,-8.41]  # oeste, este, sur, norte
LIMITS = {"velocidad": (1,50), "viento": (0.1,40), "techo": (100,12000),
          "energia": (1,20000), "vacio": (.1,200), "maximo": (.2,250),
          "embalaje": (0,20), "autonomia": (1,300), "salud": (1,100)}
DRONE = dict(nombre="DJI Matrice 350 RTK",tipo="Comercial",velocidad=8,viento=12,
             techo=5000,energia=526.4,vacio=6.47,maximo=7.4,embalaje=.2,autonomia=55,salud=100)
MODELS = {"mock":"Mock GFS + relieve", "gfs":"GFS histórico","cumira":"Cumira final · CNN + GRU"}
KINDS = ("Traslado médico","Emergencia","Búsqueda")
RATE = 60

def number(x,low,high):
    n=float(x)
    if not math.isfinite(n) or not low<=n<=high:
        raise ValueError(f"Ingrese un valor entre {low:g} y {high:g}")
    return n

def label(x,n=100):
    if not isinstance(x,str) or not 0<len(x.strip())<=n:
        raise ValueError("Revise los campos de texto obligatorios")
    return x.strip()

def area(a):
    w,e,s,n=[number(v,AREA[i-i%2],AREA[i-i%2+1]) for i,v in enumerate(a)]
    if e-w<.005 or n-s<.005:
        raise ValueError("El área de demostración es demasiado pequeña")
    return [w,e,s,n]

def point(p,a):
    lat,lon=p
    return [number(lat,a[2],a[3]),number(lon,a[0],a[1])]

def profile(d):
    if d["tipo"] not in ("Comercial","Modificado","Personalizado"):
        raise ValueError("Tipo de dron desconocido")
    out={k:number(d[k],*v) for k,v in LIMITS.items()}
    if out["maximo"]<=out["vacio"]+out["embalaje"]:
        raise ValueError("La masa máxima debe superar el peso del equipo y el embalaje")
    return dict(out,nombre=label(d["nombre"]),tipo=d["tipo"])

def model(d):
    if d["motor"] not in MODELS:
        raise ValueError("Motor de simulación desconocido")
    return dict(nombre=label(d["nombre"]),motor=d["motor"],area=area(d["area"]))

def attachment(d):
    if not d:
        return None
    raw=base64.b64decode(d["base64"],validate=True)
    if len(raw)>1500000 or not raw.startswith((b"%PDF-",b"\xff\xd8\xff",b"\x89PNG\r\n\x1a\n")):
        raise ValueError("Adjunte un PDF, JPEG o PNG de hasta 1,5 MB")
    return {"nombre":label(d["nombre"],150),"base64":d["base64"]}

DEFAULT_ITEMS = [
    ("m350","drone",DRONE),
    ("m300","drone",dict(DRONE,nombre="DJI Matrice 300 RTK · hélices 2110",tipo="Comercial",
                         vacio=6.3,maximo=7.0,energia=548,techo=5000,embalaje=.2)),
    ("m350m","drone",dict(DRONE,nombre="M350 · kit ligero",tipo="Modificado",embalaje=.08)),
    ("ligero","drone",dict(DRONE,nombre="Andino ligero · prototipo simulado",tipo="Personalizado",vacio=2.1,maximo=2.55,embalaje=.05,autonomia=32,energia=160,velocidad=9,techo=4300)),
    ("carga","drone",dict(DRONE,nombre="Andino de carga · prototipo simulado",tipo="Personalizado",vacio=12,maximo=17.5,embalaje=.5,energia=1800,autonomia=45,velocidad=12,techo=4900)),
    ("alcance","drone",dict(DRONE,nombre="Andino de alcance · prototipo simulado",tipo="Personalizado",vacio=5,maximo=6.4,embalaje=.2,energia=900,autonomia=85,velocidad=13,techo=5200)),
    ("brigada","drone",dict(DRONE,nombre="Brigada local · prototipo simulado",tipo="Personalizado",vacio=1.4,maximo=1.8,embalaje=.1,energia=80,autonomia=8,velocidad=5,techo=4200)),
    ("regional","drone",dict(DRONE,nombre="Rescate regional · prototipo simulado",tipo="Personalizado",vacio=9,maximo=12,embalaje=.3,energia=2400,autonomia=110,velocidad=13,techo=5400)),
    ("cumira-regional","model",dict(nombre="Cumira · Cordillera Blanca",motor="cumira",area=AREA)),
    ("andino","model",dict(nombre="Andes v1 · mock",motor="mock",area=AREA)),
    ("cumira-final","model",dict(nombre="Cumira final · CNN + GRU",motor="cumira",area=AREA)),
    ("base","model",dict(nombre="GFS · referencia",motor="gfs",area=AREA)),
]

def execute(db,sql,params=()):
    if not isinstance(db,sqlite3.Connection):
        sql=sql.replace("?","%s")
    return db.execute(sql,params)

def seed(db):
    for key,kind,value in DEFAULT_ITEMS:
        execute(db,"INSERT INTO items(id,kind,data) VALUES(?,?,?) ON CONFLICT(id) DO NOTHING",
                (key,kind,json.dumps(value)))

@lru_cache(maxsize=1)
def postgres_pool():
    from psycopg_pool import ConnectionPool
    return ConnectionPool(min_size=1,max_size=8,timeout=10,check=ConnectionPool.check_connection)

def initialize():
    if not os.getenv("PGHOST"):
        return
    with postgres_pool().connection() as db:
        db.execute("SELECT pg_advisory_xact_lock(761032)")
        db.execute("CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, kind TEXT NOT NULL, data TEXT NOT NULL, rowid BIGSERIAL UNIQUE)")
        db.execute("CREATE TABLE IF NOT EXISTS migrations (id TEXT PRIMARY KEY)")
        if not db.execute("SELECT 1 FROM migrations WHERE id='legacy-sqlite'").fetchone():
            path=Path(os.getenv("CACHE_DIR","app/cache"))/"ayrni.sqlite"
            if path.exists():
                from contextlib import closing
                with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as old:
                    for record in old.execute("SELECT id,kind,data FROM items ORDER BY rowid"):
                        db.execute("INSERT INTO items(id,kind,data) VALUES(%s,%s,%s)",record)
            db.execute("INSERT INTO migrations VALUES('legacy-sqlite')")
        seed(db)

@contextmanager
def database():
    if os.getenv("PGHOST"):
        with postgres_pool().connection() as db:
            yield db
        return
    folder=Path(os.getenv("CACHE_DIR","app/cache"))
    folder.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(folder/"ayrni.sqlite",timeout=20)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, kind TEXT, data TEXT)")
            seed(db)
            yield db
    finally:
        db.close()

def get(db,key,kind,for_update=False):
    sql="SELECT data FROM items WHERE id=? AND kind=?"
    if for_update and not isinstance(db,sqlite3.Connection):
        sql+=" FOR UPDATE"
    row=execute(db,sql,(key,kind)).fetchone()
    if not row:
        raise ValueError("Registro desconocido")
    return json.loads(row[0])

def state():
    with database() as db:
        result={k:{} for k in ("model","drone","request")}
        for key,kind,data in db.execute("SELECT id,kind,data FROM items ORDER BY rowid DESC"):
            obj=json.loads(data)
            for field in ("permiso","adjunto"):
                if obj.get(field):
                    obj[field]={"nombre":obj[field]["nombre"]}
            if kind=="request" and obj.get("inicio") and time.time()>=obj["inicio"]+obj["plan"]["total_min"]*60/RATE:
                if obj["estado"]=="En vuelo":
                    obj["estado"]="Finalizada"
                    obj["historia"].append([obj["inicio"]+obj["plan"]["total_min"]*60/RATE,"Simulador","Finalizada"])
                    execute(db,"UPDATE items SET data=? WHERE id=? AND data=?",(json.dumps(dict(json.loads(data),estado=obj["estado"],historia=obj["historia"])),key,data))
            result[kind][key]=obj
        try:
            current=cumira.current_forecast()
            stamps=sorted(current["fields"])
            outlook=dict(desde=stamps[0],hasta=stamps[-1],descarga=current["descarga"])
        except ValueError:
            outlook=None
        for m in result["model"].values():
            m["disponible"]=True
        return dict(result,area=AREA,ahora=time.time(),factor=RATE,modelo_preferido="cumira-regional",pronostico=outlook)

@lru_cache(maxsize=2)
def reference(include_gfs=True):
    folder=Path(os.getenv("DATA_DIR","data"))
    static=static_grid(folder/"static.npz")
    if not include_gfs:
        return static,(),None
    with np.load(folder/"train.npz") as f:
        return static,f["times"],f["X"]

def future_departure(date,hour):
    try:
        local=datetime.strptime(f"{date} {hour}","%Y-%m-%d %H:%M")
    except (TypeError,ValueError) as exc:
        raise ValueError("Selecciona la fecha y hora de salida en Lima.") from exc
    utc=local+timedelta(hours=5)
    if utc<=datetime.now(timezone.utc).replace(tzinfo=None):
        raise ValueError("La salida ya pasó. Elige una fecha y hora futura de Lima.")
    return utc

def request_fields(d,m,historical=False):
    b=point(d["b"],m["area"])
    a=point(d["a"],m["area"]) if d.get("a") is not None else None
    if a is not None and np.linalg.norm((np.array(a)-b)*METRES_PER_DEGREE)<100:
        raise ValueError("Separe los puntos de la ruta al menos 100 m")
    if not historical:
        future_departure(d.get("fecha"),d.get("hora"))
    if d["tipo"] not in KINDS:
        raise ValueError("Tipo de misión desconocido")
    hour=datetime.strptime(d["hora"],"%H:%M").strftime("%H:%M")
    return dict(a=a,b=b,tipo=d["tipo"],contenido=label(d["contenido"],500),peso=number(d["peso"],0,100),
                hora=hour,modelo=d["modelo"],fecha=d.get("fecha"),radio=number(d.get("radio",300),25,5000))

def evaluate(req,m,drone,reserve):
    live=bool(req.get("fecha"))
    static,times,x=reference(include_gfs=not live and m["motor"]!="cumira")
    lat,lon=static["wrf_lats"],static["wrf_lons"]
    axes=(static["gfs_lats"],static["gfs_lons"]) if m["motor"]=="gfs" else (lat,lon)
    if live:
        start=future_departure(req["fecha"],req["hora"])
        current=cumira.current_forecast()
        learned,manifest=current["fields"],current["manifest"] if m["motor"]=="cumira" else None
        times,x=current["times"],current["x"]
        if start.strftime(FORMAT) not in learned or (start+timedelta(hours=1)).strftime(FORMAT) not in learned:
            raise ValueError("La salida queda fuera del pronóstico publicado. Selecciona una hora dentro de la ventana mostrada.")
    else:
        learned,manifest=cumira.predictions() if m["motor"]=="cumira" else ({},None)
        start=datetime.fromisoformat("2024-02-18T"+req["hora"])+timedelta(hours=5)
    lookup={str(t):i for i,t in enumerate(times)}
    @lru_cache(maxsize=12)
    def field(hour):
        if m["motor"]=="cumira":
            return learned.get(hour)
        idx=lookup.get(hour)
        if idx is None:
            return None
        return mock_fields(window(x,times,datetime.strptime(hour,FORMAT)),static) if m["motor"]=="mock" else x[idx]
    @lru_cache(maxsize=256)
    def timed_grid(clock):
        data=field(clock.strftime(FORMAT))
        if not live or data is None or clock.minute==clock.second==clock.microsecond==0:
            return data
        nxt=field((clock+timedelta(hours=1)).strftime(FORMAT))
        if nxt is None:
            return None
        weight=(clock.minute*60+clock.second+clock.microsecond/1e6)/3600
        return data*(1-weight)+nxt*weight
    def weather(clock,p):
        data=timed_grid(clock)
        return None if data is None else interpolate(data,*axes,p)
    p,q=np.array(req["a"]),np.array(req["b"])
    data=timed_grid(start)
    if data is None:
        raise ValueError("Hora fuera del archivo histórico")
    from rutas import resample
    grid=resample(data,axes,(lat,lon)) if m["motor"]=="gfs" else data
    paths=corridors(p,q)
    auto=astar(grid,static["dem"],(lat,lon),p,q,drone["velocidad"],drone["viento"],drone["techo"])
    if auto is not None:
        paths["Ruta A*"]=auto
    choices=[]
    omitted=[]
    if auto is None:
        reasons=[]
        for name,point_xy in [("origen",p),("destino",q)]:
            i,j=int(np.argmin(abs(lat-point_xy[0]))),int(np.argmin(abs(lon-point_xy[1])))
            rh,t,u,v=grid[i,j]
            wind=float(np.hypot(u,v))
            height=float(static["dem"][i,j])+60
            if wind>=drone["viento"]:
                reasons.append(f"celda de {name}: viento {wind:.1f} m/s, límite {drone['viento']:g} m/s")
            if height>drone["techo"]:
                reasons.append(f"celda de {name}: requiere {height:.0f} m, techo {drone['techo']:g} m")
            if t<273.15 and rh>=85:
                reasons.append(f"celda de {name}: {t-273.15:.1f} °C y humedad {rh:.0f} %")
        why=", ".join(reasons) or f"Ninguna secuencia continua de celdas cumple viento < {drone['viento']:g} m/s, techo ≤ {drone['techo']:g} m, avance > 2 m/s y el umbral de frío húmedo."
        omitted.append(dict(ruta="Ruta A*",estado="Sin trazado",motivo=why))
    w,e,s,n=m["area"]
    for name,coords in paths.items():
        if not all(s<=y<=n and w<=z<=e for y,z in coords):
            omitted.append(dict(ruta=name,estado="Fuera de cobertura",motivo="El trazado sale del área configurada para el modelo."))
            continue
        r=mission(start,weather,lambda t:interpolate(static["dem"],lat,lon,t),req["peso"]+drone["embalaje"],drone["salud"]/100,coords,"Configurado",reserve,drone)
        choices.append(dict(r,ruta=name,km=round(float(np.linalg.norm(np.diff(coords,axis=0)*METRES_PER_DEGREE,axis=1).sum()/1000),2),coords=coords.tolist()))
    valid=[c for c in choices if c["estado"] in ("Precaución","Favorable en simulación")]
    best=min(valid,key=lambda c:(c["estado"]!="Favorable en simulación",c["energia_Wh"])) if valid else choices[0]
    coords=np.array(best["coords"])
    relative=(coords-np.array([-9.34744,-77.59839]))*METRES_PER_DEGREE
    spans=np.diff(relative,axis=0)
    fraction=np.clip(-np.sum(relative[:-1]*spans,axis=1)/np.maximum((spans**2).sum(axis=1),1e-10),0,1)
    distance=np.linalg.norm(relative[:-1]+fraction[:,None]*spans,axis=1).min()/1000
    def forecast_summary(track):
        samples=[]
        for location,idx in [("Origen",0),("Punto intermedio",len(track)//2),("Destino",-1)]:
            rh,t,u,v=weather(start,track[idx])
            samples.append(dict(lugar=location,coord=track[idx].tolist(),temperatura=round(float(t-273.15),1),
                                humedad=round(float(rh),1),viento=round(float(np.hypot(u,v)),1),
                                u=round(float(u),1),v=round(float(v),1)))
        return dict(fecha=req.get("fecha") or "2024-02-18",hora=req["hora"],muestras=samples,
                    resolucion_km=27 if m["motor"]=="gfs" else 3,actual=live,
                    descarga=current["descarga"] if live else None,limite_viento=drone["viento"])
    for choice in choices:
        choice["meteorologia"]=forecast_summary(np.array(choice["coords"]))
        if valid and choice is not best and choice in valid:
            choice["comparacion"]=(f"Mayor consumo que {best['ruta']}: {choice['energia_Wh']} frente a {best['energia_Wh']} Wh."
                                  if choice["estado"]==best["estado"] and choice["energia_Wh"]>best["energia_Wh"]
                                  else "La opción recomendada tiene menor nivel de precaución." if choice["estado"]!=best["estado"]
                                  else "Empate en la energía estimada a la precisión mostrada.")
    wx=best["meteorologia"]
    return dict(best,fuente_meteo=MODELS[m["motor"]],commit=cumira.COMMIT if manifest else None,manifiesto=manifest,viable=bool(valid),km=round(float(np.linalg.norm(np.diff(coords,axis=0)*METRES_PER_DEGREE,axis=1).sum()/1000),2),
                aerodromo_km=round(float(distance),1),alternativas=[{k:v for k,v in c.items() if k!="perfil_tramo"} for c in choices]+omitted)

def change(action,d):
    with database() as db:
        key=uuid.uuid4().hex[:12]
        if action in ("drone","model"):
            obj=profile(d) if action=="drone" else model(d)
            execute(db,"INSERT INTO items(id,kind,data) VALUES(?,?,?)",(key,action,json.dumps(obj)))
            return {"id":key}
        role=d["rol"]
        if action in ("crear","reenviar","aprobar","ajustar") and role!="Jefe de microrred" or action in ("evaluar","proponer","devolver","rechazar","sincronizar","iniciar") and role!="Operador":
            raise ValueError("Acción no disponible para este rol")
        if action=="crear":
            req=request_fields(d,get(db,d["modelo"],"model"))
            req.update(estado="Solicitada",historia=[],revision=0,adjunto=attachment(d.get("adjunto")))
        else:
            key=d["id"]
            req=get(db,key,"request",for_update=True)
            if req["revision"]!=d["revision"]:
                raise ValueError("La solicitud cambió. Actualice la bandeja")
            required={"reenviar":"Devuelta","aprobar":"Pendiente de aprobación","ajustar":"Pendiente de aprobación","evaluar":"Solicitada","proponer":"Solicitada","devolver":"Solicitada","rechazar":"Solicitada","sincronizar":"Aprobada","iniciar":"Sincronizada"}
            if req["estado"]!=required.get(action):
                raise ValueError("Esta acción ya no corresponde al estado de la solicitud")
            if action=="reenviar":
                req.update(request_fields(d,get(db,d["modelo"],"model"),historical=not req.get("fecha") and not d.get("fecha")),estado="Solicitada")
                if d.get("adjunto"):
                    req["adjunto"]=attachment(d["adjunto"])
            elif action=="ajustar":
                req.update(estado="Solicitada",observacion=label(d["nota"],500))
                for k in ("propuesta","plan","referencia","permiso","dron","reserva"):
                    req.pop(k,None)
            elif action in ("devolver","rechazar"):
                req.update(estado="Rechazada" if action=="rechazar" else "Devuelta",observacion=label(d["nota"],500))
                latest=(req.get("evaluaciones") or [None])[-1]
                if latest and not latest["resultado"]["viable"]:
                    result=latest["resultado"]
                    req["causa_tecnica"]=f"Última evaluación a las {latest['hora']}, {latest['dron']}, {result['ruta']}: {result['motivo']}"
            elif action in ("evaluar","proponer"):
                m=get(db,d["modelo"],"model")
                params=dict(req,**{k:d[k] for k in ("a","b","hora","modelo")})
                if req.get("fecha"):
                    params["fecha"]=d.get("fecha",req["fecha"])
                proposal=request_fields(params,m,historical=not req.get("fecha"))
                if proposal["a"] is None:
                    raise ValueError("El operador debe confirmar un punto de partida.")
                deviation=np.linalg.norm((np.array(proposal["b"])-req["b"])*METRES_PER_DEGREE)
                if deviation>req.get("radio",300):
                    raise ValueError(f"El destino propuesto dista {deviation:.0f} m del punto solicitado. Radio permitido: {req.get('radio',300):g} m.")
                drone=get(db,d["dron"],"drone")
                reserve=number(d["reserva"],5,80)
                calc=evaluate(proposal,m,drone,reserve)
                if action=="evaluar":
                    entry=dict(fecha=time.time(),hora=proposal["hora"],a=proposal["a"],b=proposal["b"],peso=req["peso"],
                               dron=drone["nombre"],modelo=m["nombre"],reserva=reserve,
                               resultado={k:v for k,v in calc.items() if k not in ("perfil_tramo","coords")})
                    req.setdefault("evaluaciones",[]).append(entry)
                    execute(db,"UPDATE items SET data=? WHERE id=?",(json.dumps(req),key))
                    return dict(calc,registro=entry)
                if not calc["viable"] or d.get("revisado") is not True:
                    raise ValueError("Se requiere una ruta viable y la revisión del espacio aéreo")
                permit=attachment(d.get("permiso"))
                ref=str(d.get("referencia","")).strip()[:150]
                if (calc["aerodromo_km"]<=15 or d.get("requiere") is True) and not (ref or permit):
                    raise ValueError("Registre la coordinación simulada o adjunte el permiso")
                if req.get("fecha") and d.get("pronostico")!=calc["meteorologia"]["descarga"]:
                    raise ValueError("El pronóstico se actualizó. Recalcula y revisa la ruta antes de enviar.")
                req.update(propuesta=proposal,plan=calc,dron=d["dron"],reserva=reserve,permiso=permit,referencia=ref,estado="Pendiente de aprobación")
            elif action=="aprobar":
                req["estado"]="Aprobada"
            elif action=="sincronizar":
                aircraft=get(db,req["dron"],"drone")
                req["enlace"]=dict(nombre=aircraft["nombre"],salud=aircraft["salud"],puntos=len(req["plan"]["coords"]),hora=time.time())
                req["estado"]="Sincronizada"
            elif action=="iniciar":
                req.update(estado="En vuelo",inicio=time.time())
        req["revision"]+=1
        req["historia"].append([time.time(),role,req["estado"]]+([req["observacion"]] if action in ("rechazar","devolver","ajustar") else []))
        execute(db,"INSERT INTO items(id,kind,data) VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",(key,"request",json.dumps(req)))
        return {"id":key}
