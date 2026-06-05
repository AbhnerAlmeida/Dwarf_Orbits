

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, shutil, tempfile, warnings, subprocess, h5py
import numpy as np
import matplotlib.pyplot as plt
from Rotate import Rotate as MakeRotate
from matplotlib.colors import LogNorm
from matplotlib.animation import FFMpegWriter

try:
    import imageio.v3 as iio  # fallback se ffmpeg não estiver disponível
    HAVE_IMAGEIO = True
except Exception:
    HAVE_IMAGEIO = False

# -------------- utilidades --------------

def _mass_weighted_median(values, weights):
    if len(values) == 0: 
        return np.nan
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cw = np.cumsum(w) / np.sum(w)
    j = np.searchsorted(cw, 0.5)
    return v[min(j, len(v)-1)]

def _center_and_bulk_velocity(pos, vel, mass):
    if len(mass) > 0:
        cx = _mass_weighted_median(pos[:,0], mass)
        cy = _mass_weighted_median(pos[:,1], mass)
        cz = _mass_weighted_median(pos[:,2], mass)
        vx = _mass_weighted_median(vel[:,0], mass) if vel is not None else 0.0
        vy = _mass_weighted_median(vel[:,1], mass) if vel is not None else 0.0
        vz = _mass_weighted_median(vel[:,2], mass) if vel is not None else 0.0
    else:
        cx = cy = cz = vx = vy = vz = 0.0
    return np.array([cx,cy,cz]), np.array([vx,vy,vz])

def _hist2d(posx, posy, weights=None, extent=(-25,25,-25,25), npix=512):
    x0,x1,y0,y1 = extent
    H, xe, ye = np.histogram2d(posx, posy, bins=npix,
                               range=[[x0,x1],[y0,y1]],
                               weights=weights)
    return H.T, (x0,x1,y0,y1)

def _infer_snaps_from_dir(path, pattern=r"snap_(\d+)\.hdf5"):
    rx = re.compile(pattern)
    snaps = []
    for fname in os.listdir(path):
        m = rx.match(fname)
        if m:
            snaps.append(int(m.group(1)))
    snaps = sorted(snaps)
    return snaps

def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def _ffmpeg_available():
    try:
        subprocess.run(["ffmpeg","-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return True
    except Exception:
        return False
    
def open_h5_for_rotation(file_path):
    """
    Return a temporary h5py.File opened in r+ mode, copied from file_path.
    Caller can modify safely; nothing touches the original file.
    """
    tmpdir = tempfile.mkdtemp(prefix="h5copy_")
    tmp_path = os.path.join(tmpdir, os.path.basename(file_path))
    shutil.copy(file_path, tmp_path)
    f = h5py.File(tmp_path, "r+")   # open copy read/write
    return f, tmp_path


# -------------- leitor genérico de HDF5 --------------

def load_parttype(file_path, parttype="PartType0", Rad = 10,  Rotate = False, Time = None):
    
    f_copy, tmp_path = open_h5_for_rotation(file_path)
    
    # build a dict of arrays you need
    parts = {}
    for name in ("PartType0", "PartType4", "PartType1"):
        if name in f_copy:
            # Only rotate if requested
            if Rotate:
                f_copy = MakeRotate(f_copy, Rad, z = 0)
                
            grp = f_copy[name]
            P = grp["Coordinates"][:] if "Coordinates" in grp else None
            V = grp["Velocities"][:]  if "Velocities"  in grp else None
            M = grp["Masses"][:]      if "Masses"      in grp else None
           
            parts[name] = (P, V, M)
  
        # then pick the requested parttype arrays from `parts` for plotting
        pos, vel, mass = parts.get(parttype, (None, None, None))
        meta = {}
        # tenta extrair redshift/tempo se existir:
        if "Header" in f_copy:
            hdr = f_copy["Header"].attrs
            a = float(hdr.get("Time", 1.0))
            if Time == 'z':
                meta["a"] = a
                meta["z"] = (1.0/a) - 1.0 if a > 0 else np.nan
            elif Time == None:
                meta["time"] = a
        pos = np.array(pos) if pos is not None else None
        vel = np.array(vel) if vel is not None else None
        mass = np.array(mass) if mass is not None else None
        
        f_copy.close()
        shutil.rmtree(os.path.dirname(tmp_path))  # delete the temp copy
    
        return pos, vel, mass, meta

# -------------- criação de um frame --------------

def make_frame_from_file(
    file_path,
    parttype="PartType0",
    axis="x",
    width=25.0,
    Rad = 5,
    param="Mass",       # "Mass" (contagem/masa superficial) | "SFR" | "T" se existir
    npix=512,
    vmin=None,
    vmax=None,
    cmap="bone",
    logscale=True,
    show_vel=False,
    max_particles=None,
    Rotate = False,
    CenterMass = False,
    Time = None
):
    """
    Retorna (fig, ax, img_array, extent, zlabel)
    """
    # Lê o parttype pedido (fallback: tenta estrelas se gás ausente)
    pos, vel, mass, meta = load_parttype(file_path, parttype=parttype,  Rad = Rad, Rotate = Rotate, Time = Time)
    if pos is None:
        # fallback para estrelas
        parttype_fallback = "PartType4" if parttype == "PartType0" else "PartType0"
        pos, vel, mass, meta = load_parttype(file_path, parttype=parttype_fallback, width = width, Rotate = Rotate, Time = Time)
        if pos is None:
            return None, None, None, None, None

    # limita N se pedido (para não pesar)
    if max_particles is not None and len(pos) > max_particles:
        sel = np.random.choice(len(pos), max_particles, replace=False)
        pos = pos[sel]
        vel = vel[sel] if vel is not None else None
        mass = mass[sel] if mass is not None else None

    # centro e velocidade média
    if CenterMass:
        cen, vbulk = _center_and_bulk_velocity(pos, vel, mass if mass is not None else np.ones(len(pos)))
        pos = pos - cen
        if vel is not None:
            vel = vel - vbulk

    # escolhe o plano de projeção
    if axis.lower() == "x":
        x, y = pos[:,0], pos[:,2]
        vx, vy = (vel[:,0], vel[:,2]) if vel is not None else (None,None)
    elif axis.lower() == "z":
        x, y = pos[:,0], pos[:,1]
        vx, vy = (vel[:,0], vel[:,1]) if vel is not None else (None,None)
    else:
        # eixo "y"
        x, y = pos[:,0], pos[:,2]
        vx, vy = (vel[:,0], vel[:,2]) if vel is not None else (None,None)

    extent = (-width, width, -width, width)

    # escolhe peso
    weights = None
    if param is None:
        weights = None  # contagem
    elif param == "Mass":
        weights = mass if mass is not None else None
    elif param == "SFR":
        # se existir SFR no mesmo parttype
        with h5py.File(file_path, "r") as f:
            if parttype in f and "StarFormationRate" in f[parttype]:
                sfr = np.array(f[parttype]["StarFormationRate"])
                weights = sfr
            else:
                weights = np.ones(len(x))
    elif param == "T":
        # se existir temperatura (ou energia interna) no gás
        with h5py.File(file_path, "r") as f:
            if parttype in f and "InternalEnergy" in f[parttype]:
                u = np.array(f[parttype]["InternalEnergy"])
                # conversão simplificada u -> T (se quiser algo mais físico, aplique seu conversor padrão)
                weights = u
            else:
                weights = np.ones(len(x))
    else:
        weights = None

    img, extent = _hist2d(x, y, weights=weights, extent=extent, npix=npix)

    fig, ax = plt.subplots(figsize=(6,6), dpi=150)
    if logscale:
        # evita log de zero:
        img_show = np.where(img>0, img, np.nan)
        if vmin == None or vmax == None:
            norm = LogNorm(vmin=vmin if vmin else max(np.nanmin(img_show), 1e-6),
                           vmax=vmax if vmax else np.nanmax(img_show))
        else:
            norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        img_show = img
        from matplotlib.colors import Normalize
        norm = Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(img_show, extent=extent, origin='lower', cmap=cmap, norm=norm)
    ax.set_xlabel(r'$x/\mathrm{kpc}$')
    ax.set_ylabel(r'$y/\mathrm{kpc}$' if axis.lower()=="z" else r'$z/\mathrm{kpc}$')
    zlabel = None
    if "z" in meta and np.isfinite(meta["z"]):
        z = meta["z"]
        zlabel = f"z = {z:.2f}" if abs(z-round(z))>0.005 else f"z = {z:.0f}"
        ax.set_title(zlabel)
    elif Time == None:
        t = meta["time"]
        tlabel = f"t = {t:.3f}" if abs(t-round(t))>0.005 else f"t = {t:.0f}"
        ax.set_title(tlabel)

    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    if param == "Mass":
        cbar.set_label(r"$\Sigma$ (arb.)")
    elif param == "SFR":
        cbar.set_label(r"$\Sigma_{\rm SFR}$ (arb.)")
    elif param == "T":
        cbar.set_label(r"$T$ (arb.)")
    else:
        cbar.set_label("Counts")

    # (opcional) campo de velocidades simplificado
    if show_vel and vx is not None:
        step = max(1, len(x)//5000)  # amostra p/ não poluir
        ax.quiver(x[::step], y[::step], vx[::step], vy[::step], scale=800, width=0.001)

    fig.tight_layout()
    return fig, ax, img, extent, zlabel

# -------------- PlotMap + vídeo --------------

def PlotMap(
    PartType="PartType0",
    snaps=None,                        # lista de inteiros; se None, infere do diretório
    snapshots_dir=None,                # caminho do diretório com os HDF5
    galaxyname = None,
    filename_pattern="snap_{snap:03d}.hdf5",
    SnapPattern = True,
    pattern= r"snap_(\d+)\.hdf5",
    axis="x",
    width=25.0,
    param="Mass",
    npix=512,
    vmin=None,
    vmax=None,
    cmap="bone",
    logscale=True,
    show_vel=False,
    max_particles=None,
    save_frames_dir=None,              # onde salvar frames (opcional)
    make_video=True,
    CenterMass = False,
    Rotate = None,
    video_path="evolution.mp4",
    fps=6
):
    """
    Gera um frame por 'snap' e, opcionalmente, monta um vídeo MP4 da evolução temporal.
    """
    assert snapshots_dir is not None, "Forneça snapshots_dir com os arquivos HDF5."

    if galaxyname != None:
        filename_pattern = galaxyname+'_'+filename_pattern
        pattern = galaxyname+'_'+pattern
    # define snaps
    if SnapPattern:
        if snaps is None:
            snaps = _infer_snaps_from_dir(snapshots_dir, pattern = pattern)  # procura por snap_XXX.hdf5
        if len(snaps) == 0:
            raise RuntimeError("Nenhum snap encontrado no diretório informado.")
    else:
        snaps = [galaxyname+'.hdf5']

    # pasta de frames
    if save_frames_dir is None:
        save_frames_dir = tempfile.mkdtemp(prefix="frames_")
    _ensure_dir(save_frames_dir)

    frame_paths = []

    for k, snap in enumerate(snaps):
        if SnapPattern:
            fname = filename_pattern.format(snap=snap)
            fpath = os.path.join(snapshots_dir, fname)
        else:
            fpath = os.path.join(snapshots_dir, snap)
        if not os.path.isfile(fpath):
            warnings.warn(f"Arquivo não encontrado: {fpath}. Pulando.")
            continue

        # Se quiser usar SUA MakeMap original, substitua o bloco abaixo por uma chamada a ela:
        # img, extent = MakeMap(ID=..., snap=..., PartType=PartType, axis=axis, Param=param, width=width, ...)
        fig, ax, _, _, zlabel = make_frame_from_file(
            fpath, parttype=PartType, axis=axis, width=width,
            param=param, npix=npix, vmin=vmin, vmax=vmax,
            cmap=cmap, logscale=logscale, show_vel=show_vel,
            max_particles=max_particles, Rotate = Rotate, CenterMass = CenterMass
        )

        out_png = os.path.join(save_frames_dir, f"frame_{k:05d}.png")
        fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        frame_paths.append(out_png)

    # monta o vídeo
    if make_video and len(frame_paths) > 0:
        made_video = False
        if _ffmpeg_available():
            try:
                writer = FFMpegWriter(fps=fps, bitrate=2000, codec="libx264")
                # re-render com matplotlib animation (abre mais rápido usando os frames gerados)
                # truque: desenhar uma figura e trocar a imagem a cada frame
                fig = plt.figure(figsize=(6,6), dpi=150)
                ax = fig.add_subplot(111)
                img0 = plt.imread(frame_paths[0])
                im = ax.imshow(img0)
                ax.axis("off")
                with writer.saving(fig, video_path, dpi=150):
                    for p in frame_paths:
                        im.set_data(plt.imread(p))
                        writer.grab_frame()
                plt.close(fig)
                made_video = True
            except Exception as e:
                warnings.warn(f"Falha no FFMpegWriter: {e}. Tentando fallback com imageio.")

        if not made_video:
            if HAVE_IMAGEIO:
                # imageio salva mp4 via plugin ffmpeg interno; se falhar, o usuário ainda fica com os PNGs
                try:
                    frames = [iio.imread(p) for p in frame_paths]
                    iio.imwrite(video_path, frames, fps=fps, codec="libx264")
                    made_video = True
                except Exception as e:
                    warnings.warn(f"Falha imageio: {e}. Vídeo não criado; frames salvos em {save_frames_dir}.")
            else:
                warnings.warn("Nem ffmpeg nem imageio disponíveis. Vídeo não criado; frames salvos.")

    return {
        "frames_dir": save_frames_dir,
        "frames": frame_paths,
        "video": os.path.abspath(video_path) if make_video and os.path.exists(video_path) else None,
    }

# -------------- exemplo de uso --------------
if __name__ == "__main__":
    # Exemplo:
    # base_dir = "/caminho/para/minha/simulacao"
    # snaps = list(range(0, 100))  # opcional; se None, infere do diretório
    # res = PlotMap(PartType="PartType0",
    #               snaps=None,
    #               snapshots_dir=base_dir,
    #               filename_pattern="snap_{snap:03d}.hdf5",
    #               axis="x",
    #               width=25.0,
    #               param="Mass",
    #               make_video=True,
    #               video_path=os.path.join(base_dir, "evolution.mp4"),
    #               fps=8)
    # print(res)
    pass
