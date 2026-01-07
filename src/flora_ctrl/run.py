import os
import subprocess

from util import get_repo_path

FLORA_ROOT = "flora/flora"
INET_ROOT = "flora/inet4.4"


def run_flora_sim(
    inifile: os.PathLike,
    output_dirname: os.PathLike,
    output_filename: str,
    vector_recording: bool = False,
) -> tuple[os.PathLike, os.PathLike, os.PathLike | None]:
    output_dir = os.path.join(os.getcwd(), output_dirname)
    os.makedirs(output_dir, exist_ok=True)

    logfile = os.path.abspath(os.path.join(output_dir, f"{output_filename}.out"))
    scalar_resultfile = os.path.abspath(os.path.join(output_dir, f"{output_filename}.sca"))
    vector_resultfile = os.path.abspath(os.path.join(output_dir, f"{output_filename}.vec"))

    cmd = [
        "opp_run",
        "-l",
        get_repo_path(os.path.join(FLORA_ROOT, "src", "flora")),
        "-n",
        f".:{get_repo_path(os.path.join(FLORA_ROOT, 'src'))}:{get_repo_path(os.path.join(INET_ROOT, 'src'))}",
        "-f",
        os.path.abspath(inifile),
        "-u",
        "Cmdenv",
        "-m",
        "-s",
        "--output-scalar-file",
        scalar_resultfile,
        "--output-vector-file",
        vector_resultfile,
        "--cmdenv-redirect-output",
        "true",
        "--cmdenv-output-file",
        logfile,
        "--**.vector-recording",
        "true" if vector_recording else "false",
    ]
    subprocess.run(
        cmd,
        cwd=get_repo_path(os.path.join(FLORA_ROOT, "simulations")),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )

    return (logfile, scalar_resultfile, vector_resultfile if vector_recording else None)
