"""Servidor de simulación. DATA_DIR contiene los archivos oficiales del reto."""
import argparse
from collections import OrderedDict
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit
import os
import math
import subprocess
from io import BytesIO
from PIL import Image
import json
import flujo
import mimetypes
import base64

from simular import generate, place

ROOT=Path(__file__).resolve().parent
DATA=Path(os.getenv("DATA_DIR","data"))
CACHE=Path(os.getenv("CACHE_DIR","app/cache"))
results=OrderedDict()
lock=Lock()


def plan(params):
    origin=params.get("origen",["Huaraz"])[0]
    dest=params.get("destino",["Marcac"])[0]
    for value in (origin,dest):
        if len(value)>60:
            raise ValueError("Coordenada demasiado larga")
        place(value)
    mode=params.get("modo",["historico"])[0]
    reserve=float(params.get("reserva",["20"])[0])
    if mode not in ("actual","historico") or not 0<reserve<90:
        raise ValueError("Modo o reserva fuera de rango")
    scenario=params.get("escenario",["Referencia"])[0]
    if scenario not in ("Referencia","Modelo mock 3 km","Frío y viento","Viento del oeste"):
        raise ValueError("Escenario desconocido")
    if mode=="actual" and scenario!="Modelo mock 3 km":
        scenario="Referencia"
    specs=None
    if "equipo" in params:
        kind=params["equipo"][0]
        if kind not in ("Comercial","Modificado","Personalizado"):
            raise ValueError("Tipo de aeronave desconocido")
        defaults={"velocidad":8.,"viento":12.,"techo":5000.,"energia":526.4,"vacio":6.47,
                  "maximo":7.4,"embalaje":.2,"autonomia":55.,"carga":.5,"salud":100.}
        specs={k:float(params.get(k,[v])[0]) for k,v in defaults.items()}
        if kind=="Comercial":
            specs.update({k:v for k,v in defaults.items() if k not in ("carga","embalaje","salud")})
        if any(not math.isfinite(v) or v<0 or v>100000 for v in specs.values()):
            raise ValueError("Ficha técnica con valor inválido")
        if min(specs[k] for k in ("velocidad","viento","energia","vacio","maximo","autonomia","salud","techo"))<=0 or specs["salud"]>100:
            raise ValueError("Verifique energía, velocidad, batería y límites del dron")
        specs["nombre"]={"Comercial":"DJI Matrice 350 RTK","Modificado":"M350 modificado (simulación)","Personalizado":"Dron personalizado"}[kind]
    key=(origin,dest,mode,reserve,scenario,tuple(specs.items()) if specs else None)
    with lock:
        cached=results.get(key)
        if cached and monotonic()-cached[0]<900:
            results.move_to_end(key)
            return cached[1]
        with TemporaryDirectory() as directory:
            out=Path(directory)/"resultado.html"
            generate(argparse.Namespace(datos=DATA,origen=origin,destino=dest,reserva=reserve,
                     actual=mode=="actual",cache=CACHE,horas=24,inicio=None,salida=out,specs=specs,scenario=scenario))
            body=out.read_bytes()
        results[key]=(monotonic(),body)
        if len(results)>8:
            results.popitem(last=False)
        return body


class Handler(BaseHTTPRequestHandler):
    def reply(self,status,body,mime):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.startswith("/api/"):
            try:
                size=int(self.headers.get("Content-Length",0))
                if self.headers.get("Content-Type","").split(";")[0]!="application/json" or not 0<size<2_100_000:
                    raise ValueError("Use JSON con un archivo de hasta 1,5 MB")
                result=flujo.change(self.path[5:],json.loads(self.rfile.read(size)))
                self.reply(200,json.dumps(result,allow_nan=False).encode(),"application/json")
            except (ValueError,KeyError,TypeError,IndexError,OverflowError) as exc:
                self.reply(422,json.dumps({"error":str(exc)}).encode(),"application/json")
            return
        if self.path!="/ocr":
            self.send_error(404)
            return
        try:
            size=int(self.headers.get("Content-Length",0))
            if not 0<size<=2_000_000:
                raise ValueError("Use una foto de hasta 2 MB")
            with Image.open(BytesIO(self.rfile.read(size))) as img:
                if img.format not in ("PNG","JPEG","WEBP") or img.width*img.height>12_000_000:
                    raise ValueError("Use JPEG, PNG o WebP de hasta 12 megapíxeles")
                img.thumbnail((1800,1800))
                buf=BytesIO()
                img.convert("L").save(buf,format="PNG")
            run=subprocess.run(["tesseract","stdin","stdout","-l","spa+eng"],input=buf.getvalue(),
                               capture_output=True,timeout=20,check=True)
            body=json.dumps({"texto":run.stdout.decode("utf8")[:4000]}).encode()
            status=200
        except (OSError,ValueError,subprocess.SubprocessError,Image.DecompressionBombError):
            body=b'{"error":"OCR no disponible para esta imagen. Puede escribir los datos."}'
            status=422
        self.send_response(status)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url=urlsplit(self.path)
        status=200
        try:
            if url.path=="/api/estado":
                self.reply(200,json.dumps(flujo.state()).encode(),"application/json")
                return
            elif url.path=="/api/adjunto":
                params=parse_qs(url.query)
                field=params.get("campo",[""])[0]
                if field not in ("permiso","adjunto"):
                    raise ValueError("Adjunto desconocido")
                with flujo.database() as db:
                    item=flujo.get(db,params.get("id",[""])[0],"request").get(field)
                if not item:
                    raise ValueError("Adjunto inexistente")
                self.send_response(200)
                self.send_header("Content-Disposition","attachment")
                self.send_header("Content-Type","application/octet-stream")
                self.end_headers()
                self.wfile.write(base64.b64decode(item["base64"]))
                return
            elif url.path in ("/","/index.html") or url.path in {"/web/"+n for n in ("leaflet.css","leaflet.js","mapa.js","experiencia.js","ayrni.css","ayrni.js","elevaciones.js","relieve.jpg","marca.svg","portada.svg","inter.ttf","manrope.ttf")}:
                name="index.html" if url.path in ("/","/index.html") else url.path.split("/")[-1]
                self.reply(200,(ROOT/"web"/name).read_bytes(),mimetypes.guess_type(name)[0] or "application/octet-stream")
                return
            elif url.path=="/plan":
                body=plan(parse_qs(url.query,max_num_fields=24))
            elif url.path=="/laboratorio":
                body=(ROOT/"simulacion.html").read_bytes()
            elif url.path=="/health":
                with flujo.database() as db:
                    db.execute("SELECT 1").fetchone()
                body=b"ok"
            else:
                self.send_error(404)
                return
        except (ValueError,KeyError,OSError) as exc:
            status=422
            body=('<html lang="es"><meta charset="utf-8"><title>Evaluación no disponible</title>'
                  '<h1>Evaluación no disponible</h1><p>'+escape(str(exc))+
                  '</p><a href="/">Volver al simulador histórico</a></html>').encode()
        self.send_response(status)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__=="__main__":
    flujo.initialize()
    ThreadingHTTPServer(("0.0.0.0",int(os.getenv("PORT","8080"))),Handler).serve_forever()




