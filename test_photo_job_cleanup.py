"""Exercise the real FastAPI entry point; no inference or external API calls."""
import asyncio
import importlib
import time
import unittest
from unittest.mock import AsyncMock, patch

import httpx


class PhotoJobCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = importlib.import_module('backend-main')
        self.backend.photo_job_store.clear()
        self.interval = patch.object(self.backend, 'PHOTO_JOB_CLEANUP_INTERVAL_SECONDS', 0.01)
        self.interval.start()
        self.lifespan = self.backend.app.router.lifespan_context(self.backend.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.backend.app), base_url='http://test')

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None,None,None)
        self.interval.stop()
        self.backend.photo_job_store.clear()
        self.assertIsNone(self.backend._photo_cleanup_task)

    async def test_real_photo_routes_retain_fresh_and_active_jobs(self):
        backend = self.backend
        gate = asyncio.Event()
        async def analysis(*args):
            await gate.wait()
            return {'rejected':False, 'category':'top'}
        with patch.object(backend,'_analyze_clothing_bytes',side_effect=analysis), patch.object(backend,'_remove_background_job_bytes',new=AsyncMock(return_value='data:image/png;base64,fixture')):
            created = await self.client.post('/process-clothing',files={'file':('fixture.jpg', b'fixture', 'image/jpeg')})
            self.assertEqual(created.status_code,200)
            self.assertEqual(created.json()['status'],'processing')
            job = created.json()['job_id']
            backend.photo_job_store[job]['updated_at'] = time.time() - backend.PHOTO_JOB_TTL_SECONDS - 2
            await asyncio.sleep(.035)
            pending = await self.client.get('/process-clothing-status/'+job)
            self.assertEqual(pending.json(),{'job_id':job,'status':'processing'})
            gate.set()
            await asyncio.wait_for(asyncio.gather(*list(backend.photo_job_tasks)),1)
            done = await self.client.get('/process-clothing-status/'+job)
            self.assertEqual(done.json(),{'job_id':job,'status':'done','result':{'analysis':{'rejected':False,'category':'top'},'image':'data:image/png;base64,fixture'}})
            await asyncio.sleep(.035)
            self.assertIn(job,backend.photo_job_store)

    async def test_expired_terminal_results_removed_without_photo_traffic(self):
        backend = self.backend
        now = time.time()
        for name,status,age in [('old_done','done',901),('old_error','error',901),('fresh','done',5),('old_processing','processing',1000)]:
            backend.photo_job_store[name] = {'status':status,'updated_at':now-age,'result':{'image':'data:image/png;base64,fixture'}}
        await asyncio.sleep(.035)
        self.assertEqual(set(backend.photo_job_store),{'fresh','old_processing'})
        health = await self.client.get('/')
        self.assertEqual(health.status_code,200)
        self.assertEqual(health.json()['service'],'styligma-v2')
        missing = await self.client.get('/process-clothing-status/old_done')
        self.assertEqual(missing.status_code,404)
        self.assertEqual((await self.client.get('/process-clothing-status/fresh')).json()['status'],'done')

    async def test_lifecycle_does_not_duplicate_cleanup_task(self):
        old = self.backend._photo_cleanup_task
        await self.backend._start_photo_cleanup()
        self.assertIs(self.backend._photo_cleanup_task, old)
        await self.backend._stop_photo_cleanup()
        self.assertTrue(old.cancelled())
        self.assertIsNone(self.backend._photo_cleanup_task)
        await self.backend._start_photo_cleanup()
        self.assertIsNot(self.backend._photo_cleanup_task, old)


if __name__ == '__main__':
    unittest.main()
