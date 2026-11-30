"""Download and verify the two official FMUs and isolated legacy Fortran runtime on Linux x86_64."""
from pathlib import Path
import hashlib,zipfile,tarfile,sys
import requests
R=Path(__file__).resolve().parent
sources=[
 ('office.fmu','plant','multizone_office_simple_air','27da2cf751bdfa5d3f55ffc29151bebeba04a2f3c151b3ac8a91f084e966afe0'),
 ('bestest.fmu','bestest_plant','bestest_air','158008fa3b635280a67dfed8bab5804d1f9a96d218b467dfebab77e5cbf8b86a')]
def main():
    for file,folder,case,sha in sources:
        p=R/file
        if not p.exists():
            response=requests.get(f'https://raw.githubusercontent.com/ibpsa/project1-boptest/v0.9.0/testcases/{case}/models/wrapped.fmu',timeout=120)
            response.raise_for_status();p.write_bytes(response.content)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,case
        with zipfile.ZipFile(p) as archive:archive.extractall(R/folder)
    p=R/'libgfortran4.tar.bz2'
    if not p.exists():
        res=requests.get('https://conda.anaconda.org/conda-forge/linux-64/libgfortran4-7.5.0-h14aa051_20.tar.bz2',timeout=60)
        res.raise_for_status();p.write_bytes(res.content)
    assert hashlib.md5(p.read_bytes()).hexdigest()=='a072eab836c3a9578ce72b5640ce592d'
    lib=R/'runtime/lib';lib.mkdir(exist_ok=True,parents=True)
    with tarfile.open(p) as archive:
        (lib/'libgfortran.so.4.0.0').write_bytes(archive.extractfile('lib/libgfortran.so.4.0.0').read())
    link=lib/'libgfortran.so.4'
    if not link.exists():link.symlink_to('libgfortran.so.4.0.0')
if __name__=='__main__':main()
