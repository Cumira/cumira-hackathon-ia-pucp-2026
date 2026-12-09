"""Búsqueda A* en la grilla meteorológica, con costes en segundos equivalentes."""
from heapq import heappush, heappop
from math import hypot
import numpy as np


def resample(fields, source_axes, axes):
    sy,sx = source_axes
    if sy[0]>sy[-1]:
        sy, fields = sy[::-1], fields[::-1]
    lat,lon = axes
    if min(lat)<min(sy) or max(lat)>max(sy) or min(lon)<min(sx) or max(lon)>max(sx):
        raise ValueError("Dominio fuera de cobertura")
    def bracket(axis, points):
        i=np.clip(np.searchsorted(axis,points)-1,0,len(axis)-2)
        return i,(points-axis[i])/(axis[i+1]-axis[i])
    i,a=bracket(sy,lat)
    j,b=bracket(sx,lon)
    west=fields[:,j]*(1-b[None,:,None])+fields[:,j+1]*b[None,:,None]
    return west[i]*(1-a[:,None,None])+west[i+1]*a[:,None,None]


def risk(fields, dem, wind_limit, ceiling):
    rh,temp,u,v = fields.transpose(2,0,1)
    blocked = ((np.hypot(u,v)>=wind_limit) | ((rh>=85)&(temp<273.15)) |
               (dem+60>ceiling) | ~np.isfinite(fields).all(axis=-1))
    return np.where(blocked,2,np.where((rh>=85)&(temp<=275.15),1,0))


def astar(fields, dem, axes, origin, destination, speed=8., wind_limit=12., ceiling=5000.):
    lat,lon = axes
    def cell(point):
        if not (lat[0]<=point[0]<=lat[-1] and lon[0]<=point[1]<=lon[-1]):
            raise ValueError("Coordenadas fuera de la grilla")
        return int(np.argmin(abs(lat-point[0]))),int(np.argmin(abs(lon-point[1])))
    start,end=cell(origin),cell(destination)
    risks=risk(fields,dem,wind_limit,ceiling)
    if risks[start]==2 or risks[end]==2:
        return None
    east=111195*np.cos(np.radians(np.mean(lat)))*lon
    north=111195*lat
    def heuristic(i,j):
        return hypot(east[j]-east[end[1]],north[i]-north[end[0]])/(speed+wind_limit)
    queue=[(heuristic(*start),0.,start)]
    cost={start:0.}
    parent={}
    while queue:
        _,g,(i,j)=heappop(queue)
        if g!=cost[i,j]:
            continue
        if (i,j)==end:
            nodes=[end]
            while nodes[-1]!=start:
                nodes.append(parent[nodes[-1]])
            points=[origin]+[[lat[a],lon[b]] for a,b in reversed(nodes)]+[destination]
            coords=np.array(points)
            return coords[np.r_[True,np.any(np.diff(coords,axis=0)!=0,axis=1)]]
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
            a,b=i+di,j+dj
            if not (0<=a<len(lat) and 0<=b<len(lon)) or risks[a,b]==2:
                continue
            if di and dj and (risks[a,j]==2 or risks[i,b]==2):
                continue
            dx,dy=east[b]-east[j],north[a]-north[i]
            dist=hypot(dx,dy)
            rh,t,u,v=(fields[a,b]+fields[i,j])*0.5
            along=(u*dx+v*dy)/dist
            cross=(u*dy-v*dx)/dist
            if abs(cross)>=speed:
                continue
            ground=(speed**2-cross**2)**0.5+along
            if ground<=2:
                continue
            factor=(1+.015*max(0.,283.15-t))*(1+.0005*max(0.,dem[a,b]-dem[i,j]))
            new=g+dist/ground*factor*(1.35 if risks[a,b]==1 else 1.)
            if new<cost.get((a,b),float('inf')):
                cost[a,b]=new
                parent[a,b]=(i,j)
                heappush(queue,(new+heuristic(a,b),new,(a,b)))
    return None

