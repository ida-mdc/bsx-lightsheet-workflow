"""usage: render.py SCRATCH OUTDIR JOBS.json [parallel] [wait_ms]; JOBS = [[name, state], ...] (thumbnail states)"""
import sys, asyncio, json
from playwright.async_api import async_playwright
S, OUT, JOBS = sys.argv[1:4]; PAR = int(sys.argv[4]) if len(sys.argv) > 4 else 4; WAIT = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
sys.path.insert(0, S); import gallery
jobs = json.load(open(JOBS)); sem = asyncio.Semaphore(PAR)
async def one(b, name, st):
    async with sem:
        pg = await b.new_page(viewport={"width":500,"height":520})
        await pg.goto(gallery.url(st)); await pg.wait_for_timeout(WAIT)
        await pg.screenshot(path=f"{OUT}/{name}.png", clip={"x":100,"y":120,"width":300,"height":300})
        await pg.close(); print("done", name, flush=True)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome",
              args=["--use-angle=swiftshader","--enable-unsafe-swiftshader","--ignore-gpu-blocklist","--no-sandbox"])
        await asyncio.gather(*[one(b, n, s) for n, s in jobs]); await b.close()
asyncio.run(main())
