"""Reproduce una evaluación histórica de un corredor sanitario en Áncash."""
import argparse
import json
from io import BytesIO
import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from datos import FORMAT, forecast, static_grid, window, mock_fields
from rutas import astar, resample, risk


HOSPITAL = np.array([-9.534568, -77.529311])
MARCAC = np.array([-9.483906, -77.539745])
AIRSPEED = 8.0
EMPTY_MASS = 6.47
BATTERY_WH = 526.4
REFERENCE_W = BATTERY_WH / (55 / 60)
METRES_PER_DEGREE = 111195 * np.array([1, np.cos(np.radians((HOSPITAL[0]+MARCAC[0])/2))])


def corridors(origin=HOSPITAL, destination=MARCAC):
    direct = np.linspace(origin, destination, 13)
    paths = {"Directo": direct}
    for name, offset in [("Desvío oeste", -3000), ("Desvío este", 3000)]:
        midpoint = (origin + destination) / 2 + [0, offset / METRES_PER_DEGREE[1]]
        paths[name] = np.vstack([np.linspace(origin, midpoint, 10),
                                 np.linspace(midpoint, destination, 10)[1:]])
    return paths


def interpolate(grid, lats, lons, point):
    if lats[0] > lats[-1]:
        grid, lats = grid[::-1], lats[::-1]
    lat, lon = point
    if not (lats[0] <= lat <= lats[-1] and lons[0] <= lon <= lons[-1]):
        raise ValueError("Fuera del dominio")
    i, j = (int(np.clip(np.searchsorted(axis, x) - 1, 0, len(axis) - 2))
            for axis, x in [(lats, lat), (lons, lon)])
    a = (lat - lats[i]) / (lats[i+1] - lats[i])
    b = (lon - lons[j]) / (lons[j+1] - lons[j])
    return ((1-a) * ((1-b)*grid[i,j] + b*grid[i,j+1])
            + a * ((1-b)*grid[i+1,j] + b*grid[i+1,j+1]))


def classify(remaining, warning, reserve=20):
    if remaining < reserve:
        return "Descartada", f"Reserva inferior al {reserve:g} %"
    if remaining < reserve+10 or warning:
        return "Precaución", "Margen estrecho o frío húmedo"
    return "Favorable en simulación", "Reserva y umbrales dentro del perfil"


def mission(start, weather, terrain, kit, health, points=None, vehicle="M350", reserve=20, specs=None):
    clock, energy, warning = start, 0.0, False
    # Aproximación local este/norte en metros para un corredor de pocos km.
    scale = METRES_PER_DEGREE[::-1]
    if points is None:
        points = np.linspace(HOSPITAL, MARCAC, 13)
    speed_air, limit, ceiling = (AIRSPEED,12.,5000.) if vehicle=="M350" else (20.,12.,5200.)
    capacity, empty, max_mass, packaging = BATTERY_WH, EMPTY_MASS, 7.4, .2
    endurance=55 if vehicle=="M350" else 60
    if specs:
        speed_air, limit, ceiling, capacity, empty, max_mass, packaging, endurance = (
            specs[k] for k in ("velocidad","viento","techo","energia","vacio","maximo","embalaje","autonomia"))
    trace = []
    distance_total = 0.
    for leg, path in [("ida", points), ("regreso", points[::-1])]:
        mass = empty + (kit if leg == "ida" else packaging)
        for p, q in zip(path, path[1:]):
            mid = (p + q) / 2
            field = weather(clock, mid)
            heights = np.array([terrain(p), terrain(q)])
            if field is None or not np.all(np.isfinite([*field, *heights])):
                return {"estado":"Datos insuficientes", "motivo":f"Falta cobertura en {leg}"}
            rh, kelvin, u, v = field
            where=f"{leg}, km {distance_total/1000:.1f}, {(clock-timedelta(hours=5)):%H:%M} Lima"
            wind=np.hypot(u,v)
            failures=[]
            if wind>=limit:
                failures.append(f"viento de {wind:.1f} m/s frente al límite de {limit:g} m/s")
            if kelvin<273.15 and rh>=85:
                failures.append(f"frío húmedo: {kelvin-273.15:.1f} °C con {rh:.0f} % de humedad (umbral: menos de 0 °C y al menos 85 %)")
            if max(heights)+60>ceiling:
                failures.append(f"requiere {max(heights)+60:.0f} m de altitud y el techo es {ceiling:g} m")
            if mass>max_mass:
                failures.append(f"masa total de {mass:.2f} kg frente al máximo de {max_mass:g} kg")
            if failures:
                return {"estado":"Descartada","motivo":f"{where}: "+", ".join(failures)}
            warning |= kelvin <= 275.15 and rh >= 85
            vector = (q-p)[::-1] * scale
            distance = np.linalg.norm(vector)
            if distance < 1e-6:
                continue
            east, north = vector / distance
            cross = u*north - v*east
            if abs(cross) >= speed_air:
                return {"estado":"Descartada", "motivo":f"{where}: viento transversal de {abs(cross):.1f} m/s frente a {speed_air:g} m/s de velocidad del dron"}
            speed = np.sqrt(speed_air**2 - cross**2) + u*east + v*north
            if speed <= 2:
                return {"estado":"Descartada", "motivo":f"{where}: avance de {speed:.1f} m/s. Se requieren más de 2 m/s"}
            seconds = distance / speed
            altitude = np.mean(heights) + 60
            # Ley simplificada de potencia inducida y atmósfera estándar.
            density_ratio = (1 - 2.25577e-5 * altitude)**4.25588
            watts = capacity/(endurance/60) * (mass/empty)**1.5 / np.sqrt(density_ratio)
            cold = 1 + 0.015 * max(0, 283.15-kelvin)
            climb = max(0, heights[1]-heights[0]) * mass * 9.81 / 0.70
            energy += (watts * seconds + climb) * cold / 3600
            clock += timedelta(seconds=float(seconds))
            distance_total += distance
            trace.append(dict(tramo=leg,km=round(float(distance_total/1000),2),
                              lat=round(float(mid[0]),6),lon=round(float(mid[1]),6),
                              elevacion_m=round(float(heights.mean())),temperatura_c=round(float(kelvin-273.15),1),
                              humedad_pct=round(float(rh),1),viento_ms=round(float(np.hypot(u,v)),1),
                              frontal_ms=round(float(-(u*east+v*north)),1),lateral_ms=round(float(cross),1),
                              consumo_Wh=round(float(energy),1),minuto=round((clock-start).total_seconds()/60,1)))
        # Un minuto equivalente de maniobras por tramo, incluido ascenso inicial.
        energy += watts * cold / 60
        clock += timedelta(minutes=1)
        if leg == "ida":
            arrival = (clock - start).total_seconds()/60
            clock += timedelta(minutes=3)  # Entrega en tierra, motores apagados.
    remaining = 100 * (1 - energy / (capacity * health))
    state, reason = classify(remaining, warning, reserve)
    if remaining < reserve:
        reason=f"Consumo de {energy:.1f} Wh. Con batería útil de {capacity*health:.1f} Wh y reserva de {reserve:g} %, el presupuesto es {capacity*health*(1-reserve/100):.1f} Wh"
    elif remaining < reserve+10:
        reason=f"Reserva prevista de {remaining:.1f} %, a menos de 10 puntos del mínimo de {reserve:g} %"
    elif warning:
        reason="El trayecto cruza una celda a 2 °C o menos y con al menos 85 % de humedad"
    if remaining < 0:
        return dict(estado=state, motivo=reason,
                    energia_Wh=round(float(energy),1), perfil_tramo=trace)
    return dict(estado=state, motivo=reason, ida_min=round(arrival,1),perfil_tramo=trace,
                total_min=round((clock-start).total_seconds()/60,1),
                energia_Wh=round(float(energy),1), reserva_pct=round(float(remaining),1))


def terrain_image(dem, lat, lon,bounds):
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap

    # Mismo encuadre geográfico que los puntos superpuestos en vista.html.
    fig = Figure(figsize=(8, 3.4), dpi=130)
    ax = fig.add_axes([0, 0, 1, 1])
    colors = LinearSegmentedColormap.from_list("andes", ["#7e9f88", "#b0c5a6", "#d8d6b4", "#eee4c6"])
    levels = np.arange(2000, 6500, 35)
    ax.contourf(lon, lat, dem, levels=levels, cmap=colors, extend="both")
    ax.contour(lon, lat, dem, levels=levels, colors="#506b57", linewidths=.38, alpha=.48)
    ax.set_xlim(*bounds[:2])
    ax.set_ylim(*bounds[2:])
    ax.set_axis_off()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    return base64.b64encode(buf.getvalue()).decode()


CATALOG = {"Huaraz":HOSPITAL,"Marcac":MARCAC,"Paria":np.array([-9.489942,-77.517120]),
           "Marian":np.array([-9.513511,-77.503576])}


def place(value):
    if value in CATALOG:
        return CATALOG[value]
    point=np.array([float(n) for n in value.split(",")])
    if point.shape!=(2,) or not np.isfinite(point).all():
        raise ValueError("Ingrese latitud,longitud dentro del dominio")
    return point


def generate(args):
    static=static_grid(args.datos/"static.npz")
    dem,lat,lon=(static[k] for k in ("dem","wrf_lats","wrf_lons"))
    coarse=(static["gfs_lats"],static["gfs_lons"])
    origin,destination=place(args.origen),place(args.destino)
    if np.linalg.norm(origin-destination)<1e-6 or not 0<args.reserva<90:
        raise ValueError("Verifique extremos distintos y reserva entre 0 y 90 %")
    paths=corridors(origin,destination)
    for path in list(paths):
        points=paths[path]
        if (points[:,0].min()<lat[0] or points[:,0].max()>lat[-1] or
                points[:,1].min()<lon[0] or points[:,1].max()>lon[-1]):
            if path=="Directo":
                raise ValueError("Extremos fuera del dominio de Áncash")
            del paths[path]
    if args.actual:
        x,times,meta=forecast(static,args.cache,args.horas)
        start=max(datetime.strptime(str(times[2]),FORMAT),datetime.now(timezone.utc).replace(tzinfo=None,minute=0,second=0,microsecond=0))
        if args.inicio:
            start=datetime.strptime(args.inicio,"%Y-%m-%dT%H:%M")
        sources=[("GFS pronóstico",x,coarse)]
    else:
        with np.load(args.datos/"train.npz") as data:
            times=data["times"]
            x=data["X"]
            sources=[("WRF histórico",data["Y"],(lat,lon)),("GFS histórico",x,coarse)]
        start=datetime.strptime(args.inicio or "2024-02-18T11:00","%Y-%m-%dT%H:%M")
        meta=dict(estado="Archivo histórico del reto",inicio=str(times[0]),fin=str(times[-1]))
    if args.actual and datetime.strptime(str(times[-1]),FORMAT)<datetime.now(timezone.utc).replace(tzinfo=None):
        raise ValueError("El pronóstico guardado ha vencido. Abra el archivo histórico o actualice GFS.")
    window(x,times,start)
    ti={str(t):i for i,t in enumerate(times)}
    if getattr(args,"scenario","")=="Modelo mock 3 km":
        mock={}
        for offset in range(19):
            target=start+timedelta(hours=offset)
            stamp=target.strftime(FORMAT)
            if all((target-timedelta(hours=h)).strftime(FORMAT) in ti for h in (0,1,2)):
                mock[ti[stamp]]=mock_fields(window(x,times,target),static)
        sources.insert(0,("Modelo mock 3 km",mock,(lat,lon)))
        meta["mock"]="gfs-dem-v1 · media temporal 10/20/70 %, ajuste térmico por relieve; sin entrenamiento ni validación predictiva."
    rows=[]
    layers={}
    bounds=[min(origin[1],destination[1])-.10,max(origin[1],destination[1])+.10,
            min(origin[0],destination[0])-.028,max(origin[0],destination[0])+.028]
    def terrain(p):
        return interpolate(dem,lat,lon,p)
    def geometry(points):
        distance=np.linalg.norm(np.diff(points,axis=0)*METRES_PER_DEGREE,axis=1).sum()
        return dict(km=round(float(distance/1000),2),coords=points.tolist())
    geometries={name:geometry(points) for name,points in paths.items()}
    specs=getattr(args,"specs",None)
    for source,fields,axes in sources:
        def weather(clock,point):
            index=ti.get(clock.strftime(FORMAT))
            if index is not None and (not isinstance(fields,dict) or index in fields):
                return interpolate(fields[index],*axes,point)
        for h in (0,3,6,9,12):
            departure=start+timedelta(hours=h)
            index=ti.get(departure.strftime(FORMAT))
            stamp=(departure-timedelta(hours=5)).strftime("%Y-%m-%d %H:%M")
            field=None
            if index is not None and (not isinstance(fields,dict) or index in fields):
                field=resample(fields[index],axes,(lat,lon))
            scenario=getattr(args,"scenario","Referencia")
            if scenario in ("Frío y viento","Viento del oeste") and source=="WRF histórico":
                delta=np.array([0.,-3.,0.,3.]) if scenario=="Frío y viento" else np.array([0.,0.,2.,0.])
                def weather(clock,point,offset=delta):
                    idx=ti.get(clock.strftime(FORMAT))
                    return None if idx is None else interpolate(fields[idx],*axes,point)+offset
                if field is not None:
                    field=field+delta
            label="Mock · "+scenario if scenario in ("Frío y viento","Viento del oeste") and source=="WRF histórico" else source
            profiles=[("Base",.7,1,"M350"),("Batería al 80 %",.7,.8,"M350"),("Kit ligero",.4,1,"M350"),("VTOL conceptual",.7,1,"VTOL")]
            if specs:
                profiles=[(specs["nombre"],specs["carga"]+specs["embalaje"],specs["salud"]/100,"Configurado")]
            for profile,kit,health,vehicle in profiles:
                trial=dict(paths)
                speed,ceiling=(8.,5000.) if vehicle=="M350" else (20.,5200.)
                limit=12.
                if specs:
                    speed,limit,ceiling=(specs[k] for k in ("velocidad","viento","techo"))
                auto=astar(field,dem,(lat,lon),origin,destination,speed,limit,ceiling) if field is not None else None
                trial["Ruta A*"]=auto
                key=f"{label}|{stamp}|{vehicle}"
                if field is not None and key not in layers:
                    flags=risk(field,dem,limit,ceiling)
                    cells=[]
                    for i in np.where((lat>=bounds[2]-.014)&(lat<=bounds[3]+.014))[0]:
                        for j in np.where((lon>=bounds[0]-.014)&(lon<=bounds[1]+.014))[0]:
                            rh,t,u,v=field[i,j]
                            cells.append([round(float(lat[i]),5),round(float(lon[j]),5),int(flags[i,j]),
                                          round(float(t-273.15),1),round(float(rh)),round(float(u),1),
                                          round(float(v),1),int(dem[i,j])])
                    layers[key]=cells
                for name,points in trial.items():
                    if points is None:
                        result=dict(estado="Datos insuficientes" if field is None else "Descartada",
                                    motivo="Falta la hora solicitada" if field is None else "Sin camino en la grilla")
                    else:
                        result=mission(departure,weather,terrain,kit,health,points,vehicle,args.reserva,specs)
                    if name=="Ruta A*":
                        result["geometria"]=geometry(points) if points is not None else dict(coords=[],km=None)
                        if points is not None and not args.actual and source=="GFS histórico":
                            wrf=next(series for title,series,_ in sources if title=="WRF histórico")
                            def reference(clock,point):
                                idx=ti.get(clock.strftime(FORMAT))
                                return None if idx is None else interpolate(wrf[idx],lat,lon,point)
                            comparison=mission(departure,reference,terrain,kit,health,points,vehicle,args.reserva,specs)
                            result["referencia_wrf"]={k:v for k,v in comparison.items() if k!="perfil_tramo"}
                    rows.append(dict(fuente=label,perfil=profile,corredor=name,lima=stamp,**result))
    from html import escape
    template=Path(__file__).with_name("vista.html").read_text(encoding="utf8")
    settings=dict(bounds=bounds,origen=origin.tolist(),destino=destination.tolist(),reserva=args.reserva,
                  meta=meta,layers=layers,specs=specs,cell=[float(lon[1]-lon[0]),float(lat[1]-lat[0])])
    for marker,value in [("/*GEOMETRIA*/{}",geometries),("/*RESULTADOS*/[]",rows),("/*CONFIG*/{}",settings)]:
        template=template.replace(marker,json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c"))
    template=template.replace("__TERRENO__",terrain_image(dem,lat,lon,bounds))
    template=template.replace("/*OPERADOR*/",Path(__file__).with_name("operador.js").read_text(encoding="utf8"))
    template=template.replace("<!--OPERADOR-->",Path(__file__).with_name("operador.html").read_text(encoding="utf8"))
    template=template.replace("Huaraz a Marcac",escape(args.origen)+" a "+escape(args.destino))
    args.salida.write_text(template,encoding="utf8")
    print(f"{len(rows)} escenarios · {meta['estado']} · {args.salida}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datos",type=Path)
    parser.add_argument("--inicio",help="Fecha y hora UTC AAAA-MM-DDTHH:MM")
    parser.add_argument("--salida",type=Path,default=Path("simulacion.html"))
    parser.add_argument("--actual",action="store_true")
    parser.add_argument("--cache",type=Path,default=Path("app/cache"))
    parser.add_argument("--horas",type=int,default=24)
    parser.add_argument("--origen",default="Huaraz")
    parser.add_argument("--destino",default="Marcac")
    parser.add_argument("--scenario", choices=["Referencia","Modelo mock 3 km","Frío y viento","Viento del oeste"],default="Referencia")
    parser.add_argument("--reserva",type=float,default=20)
    try:
        generate(parser.parse_args())
    except (OSError,ValueError,KeyError) as error:
        parser.exit(2,f"No se pudo evaluar la misión: {error}\n")


if __name__=="__main__":
    main()


