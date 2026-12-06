# Fichier : partanen/vcm/encoder.py
# Encodage Kvazaar ultrafast en faible délai, comme le suivi de Partanen, et décodage FFmpeg en I420.
import os
import subprocess
import tempfile
import threading

import numpy as np

from .paths import KVAZAAR


def write_qp_maps_to(f, qp_maps):
    """Format binaire de --roi : pour chaque image, largeur et hauteur en int32, puis les deltas en int8."""
    for qp_map in qp_maps:
        f.write(np.array([qp_map.shape[1], qp_map.shape[0]], dtype=np.int32).tobytes())  # tofile échoue sur un tube
        f.write(qp_map.tobytes())


def kvazaar_command(seq, qp, output, roi_path=None):
    command = [KVAZAAR, "-i", "-", "--input-res", f"{seq.width}x{seq.height}", "--input-fps", str(seq.fps),
               "--preset", "ultrafast", "--gop", "0", "--qp", str(qp), "-o", output]
    return command + ["--roi", roi_path] if roi_path else command


def encode(frames, seq, qp, output, qp_maps=None, mv_dump=None):
    """Encode une liste d'images I420 et renvoie la taille du flux en octets. mv_dump : fichier où écrire les vecteurs
    du flux (suivi côté récepteur) ; sans effet sur le flux lui-même."""
    with tempfile.TemporaryDirectory() as folder:
        roi_path = None
        if qp_maps:
            roi_path = os.path.join(folder, "roi.bin")
            with open(roi_path, "wb") as f:
                write_qp_maps_to(f, qp_maps)
        command = kvazaar_command(seq, qp, output, roi_path)
        env = {**os.environ, "KVZ_MV_DUMP": mv_dump} if mv_dump else None
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   env=env)
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"Échec de l'encodage : {' '.join(command)}")
    return os.path.getsize(output)


def encode_closed_loop(frames, seq, qp, output, tracked, make_qp_map):
    """Encodage en boucle fermée pour le suivi de Partanen : Kvazaar lit la carte de QP de chaque image dans un tube au
    moment de l'encoder, et écrit ses vecteurs dans un autre (patch kvazaar_mv_dump.patch). Les boîtes de l'image t+1
    dépendent donc des vecteurs de l'image t, comme dans un vrai émetteur. Renvoie les boîtes et les vecteurs."""
    from .tracking import read_motion
    with tempfile.TemporaryDirectory() as folder:
        roi_pipe, mv_pipe = os.path.join(folder, "roi.bin"), os.path.join(folder, "mv.bin")
        os.mkfifo(roi_pipe)
        os.mkfifo(mv_pipe)
        process = subprocess.Popen(kvazaar_command(seq, qp, output, roi_pipe), stdin=subprocess.PIPE,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "KVZ_MV_DUMP": mv_pipe})

        def feed():  # les images partent dans un fil à part : Kvazaar les lit en avance, à son rythme
            for frame in frames:
                process.stdin.write(frame.tobytes())
            process.stdin.close()
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        boxes, motions = [], []
        with open(roi_pipe, "wb") as roi_out:
            motion_in = None
            for index, frame in enumerate(frames):
                boxes.append(tracked.boxes_for(index, frame))
                write_qp_maps_to(roi_out, [make_qp_map(frame, boxes[-1])])
                roi_out.flush()
                motion_in = motion_in or open(mv_pipe, "rb")  # le patch ouvre le tube à la fin de la première image
                motions.append(read_motion(motion_in, seq.width, seq.height))
                tracked.update(index, motions[-1])
        motion_in.close()
        feeder.join()
        if process.wait() != 0:
            raise RuntimeError(f"Échec de l'encodage en boucle fermée : {process.stderr.read().decode()[-500:]}")
    return boxes, motions


def decode_frames(path, seq, indices=None):
    """Décode le flux HEVC et renvoie les images I420 demandées (toutes si indices est None)."""
    command = ["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    wanted = None if indices is None else set(indices)
    frames, index = [], 0
    while chunk := process.stdout.read(seq.frame_bytes):
        if len(chunk) < seq.frame_bytes:
            break
        if wanted is None or index in wanted:
            frames.append(np.frombuffer(chunk, np.uint8).reshape(seq.height * 3 // 2, seq.width))
        index += 1
    if process.wait() != 0 or (wanted is not None and len(frames) != len(wanted)):
        raise RuntimeError(f"{path} : {len(frames)} images décodées")
    return frames
