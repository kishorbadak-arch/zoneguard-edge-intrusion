"""Turn a clean clip into CCTV-like footage (fixed, slightly off-angle, low-res, compressed, noisy).
python degrade_cctv.py in.mp4 cctv.mp4
Every step is a plain ffmpeg filter so you can describe exactly what you did in the write-up."""
import subprocess, sys

src, dst = sys.argv[1], sys.argv[2]
vf = ",".join([
    "fps=15",                                  # typical IP-camera frame rate
    "scale=960:540:flags=bilinear",            # sub-720p, not 4K
    "rotate=-2*PI/180:fillcolor=black:ow=iw:oh=ih",   # slight camera tilt / off-angle
    "crop=iw*0.94:ih*0.94",                    # drop the black corners the tilt creates
    "scale=960:540",
    "eq=brightness=-0.04:contrast=0.88:saturation=0.75:gamma=0.95",   # flat, dull sensor look
    "vignette=PI/6",                           # uneven lighting, darker corners
    "gblur=sigma=0.9",                         # soft lens
    "noise=alls=14:allf=t",                    # sensor noise
])
subprocess.run(["ffmpeg", "-y", "-i", src, "-an", "-vf", vf,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "36", "-maxrate", "600k", "-bufsize", "1200k",
                "-g", "30", dst], check=True)
