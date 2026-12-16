"""Package the verified 20-second automatic vehicle replay for the file-based GPU viewer."""
import base64
import gzip
import hashlib
import json

from hw4_live_vehicles import CALIBRATION, Replay, VIEW, VEHICLE_MODEL, vehicle_session

def recording_key(frames):
    packed = json.dumps(frames, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(packed).hexdigest()

def export_recording(replay, target, detections=None):
    frames = []
    image_tracks = []
    try:
        for k, seq in enumerate(replay.frames):
            if detections is None:
                packet = replay.step(k)
            else:
                source_seq, current = next(detections)
                if source_seq != seq:
                    raise ValueError("Camera detections and replay timestamps differ")
                packet = replay.step(k, detections=current)
            assert packet["seq"] == seq
            frames.append([{key: obj[key] for key in ("id", "cls", "dims", "pose", "body")}
                           for obj in packet["objects"]])
            image_tracks.append(packet["image_tracks"])
            if len(frames)%150 == 0:
                print("Vehicle frames", len(frames), flush=True)
    finally:
        for reader in replay.streams.values():
            reader.cap.release()
    assert len(frames) == len(replay.frames) == 600
    rig_hash = hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()
    data = json.dumps(dict(model=VEHICLE_MODEL.name,rig_sha256=rig_hash,
                           track_key=recording_key(frames),seq=replay.frames,
                           frames=frames,image_tracks=image_tracks),separators=(",",":"),allow_nan=False)
    packed = base64.b64encode(gzip.compress(data.encode(), compresslevel=5, mtime=0)).decode()
    temp = target.with_suffix(".tmp")
    temp.write_text('window.recordedVehicleData="'+packed+'";', encoding="ascii")
    temp.replace(target)

def main():
    export_recording(Replay(vehicle_session(), joint_centers=True), VIEW/"recorded_vehicles.js")


if __name__ == "__main__":
    main()
