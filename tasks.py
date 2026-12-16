import os
import sys
import uuid
import shutil
import logging

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURR_DIR not in sys.path:
    sys.path.insert(0, _CURR_DIR)

try:
    from celery_app import app
    from scraper import fetch_all_bama_ads, DEFAULT_FUEL_QUOTAS
    from publisher import publish_ad_with_processed_images
    from image_processor import process_image_file
    from config import (
        BOT_CONFIG_ENDPOINT,
        INGESTION_API_KEY,
        SITE_IMAGES_CLAIM_ENDPOINT,
        SITE_IMAGES_COMPLETE_ENDPOINT_TEMPLATE,
        SITE_IMAGES_FAIL_ENDPOINT_TEMPLATE,
        SITE_IMAGES_BATCH_SIZE,
        TEMP_IMAGE_DIR,
        LOGO_PATH,
    )
except ImportError:
    try:
        from scraper_bot.celery_app import app
        from scraper_bot.scraper import fetch_all_bama_ads, DEFAULT_FUEL_QUOTAS
        from scraper_bot.publisher import publish_ad_with_processed_images
        from scraper_bot.image_processor import process_image_file
        from scraper_bot.config import (
            BOT_CONFIG_ENDPOINT,
            INGESTION_API_KEY,
            SITE_IMAGES_CLAIM_ENDPOINT,
            SITE_IMAGES_COMPLETE_ENDPOINT_TEMPLATE,
            SITE_IMAGES_FAIL_ENDPOINT_TEMPLATE,
            SITE_IMAGES_BATCH_SIZE,
            TEMP_IMAGE_DIR,
            LOGO_PATH,
        )
    except ImportError:
        raise

import requests

logger = logging.getLogger("RaahcarCeleryTasks")


def fetch_remote_bot_config():
    """
    Fetches dynamic scraping settings from main server Django admin.
    """
    try:
        headers = {"X-API-KEY": INGESTION_API_KEY}
        resp = requests.get(BOT_CONFIG_ENDPOINT, headers=headers, timeout=12)
        if resp.status_code == 200:
            logger.info("Successfully loaded remote bot configuration from main server.")
            return resp.json()
        else:
            logger.warning(f"Failed to fetch remote config (HTTP {resp.status_code}). Using local defaults.")
    except Exception as exc:
        logger.warning(f"Error connecting to main server for config: {exc}. Using local defaults.")
    return None


@app.task(
    bind=True,
    max_retries=5,
    default_retry_delay=60,
    retry_backoff=True,
    retry_backoff_max=600,
    autoretry_for=(Exception,)
)
def publish_single_ad_task(self, ad_data):
    """
    Celery task to download images, detect/cover license plates,
    and post the ad to the main server API.
    Auto-retries up to 5 times on network failure.
    """
    source_id = ad_data.get("source_id", "unknown")
    brand = ad_data.get("brand_name", "")
    model = ad_data.get("model_name", "")
    logger.info(f"[Celery Worker] Starting task for ad {source_id} - {brand} {model}")

    try:
        from publisher import publish_ad_with_processed_images
        result = publish_ad_with_processed_images(ad_data)
        logger.info(f"[Celery Worker] Result for {source_id}: {result.get('status')}")
        return result
    except Exception as exc:
        logger.error(f"[Celery Worker] Failed to process {source_id}: {exc}. Retrying...")
        raise self.retry(exc=exc)


@app.task
def start_daily_scraping_batch_task(fuel_quotas=None, delay_seconds=None):
    """
    Celery task to fetch ads and schedule them into Redis queue based on Django Admin config.
    """
    # 1. Fetch live config from Django Admin
    remote_cfg = fetch_remote_bot_config()

    min_interval = 45
    max_interval = 150

    if remote_cfg:
        if not remote_cfg.get("is_active", True):
            logger.warning("⏸ [Scraper Task] Bot is disabled in Django Admin (is_active=False). Skipping execution.")
            return {"status": "skipped", "reason": "disabled_in_django_admin"}

        if fuel_quotas is None:
            fuel_quotas = remote_cfg.get("fuel_quotas", DEFAULT_FUEL_QUOTAS)

        min_interval = remote_cfg.get("min_interval_seconds", 45)
        max_interval = remote_cfg.get("max_interval_seconds", 150)
    else:
        if fuel_quotas is None:
            fuel_quotas = DEFAULT_FUEL_QUOTAS

    if delay_seconds is not None:
        min_interval = delay_seconds
        max_interval = delay_seconds
    elif min_interval > max_interval:
        min_interval, max_interval = max_interval, min_interval

    total_target = sum(fuel_quotas.values())
    logger.info(f"🚀 [Scraper Task] Fetching {total_target} ads across fuel quotas: {fuel_quotas}")

    allowed_brands = remote_cfg.get("allowed_brands") if remote_cfg else None
    brand_aliases = remote_cfg.get("brand_aliases") if remote_cfg else None

    ads = fetch_all_bama_ads(
        fuel_quotas=fuel_quotas,
        shuffle=True,
        allowed_brands=allowed_brands,
        brand_aliases=brand_aliases
    )
    logger.info(f"⚡ [Scraper Task] Fetched {len(ads)} valid ads. Enqueuing with randomized delays ({min_interval}s - {max_interval}s)...")

    import random
    scheduled_count = 0
    accumulated_delay = 0

    for ad in ads:
        random_step = random.randint(min_interval, max_interval)
        accumulated_delay += random_step
        publish_single_ad_task.apply_async(args=[ad], countdown=accumulated_delay)
        scheduled_count += 1

    total_hours = round(accumulated_delay / 3600, 2)
    logger.info(f"✅ [Scraper Task] Successfully enqueued {scheduled_count} ads randomly spread across ~{total_hours} hours.")
    return {
        "status": "enqueued",
        "total_ads": scheduled_count,
        "min_interval": min_interval,
        "max_interval": max_interval,
        "total_spread_hours": total_hours
    }


@app.task(name="tasks.poll_site_images_task")
def poll_site_images_task():
    """
    Polls the main Django server for pending site-uploaded CarImage records
    and dispatches each claimed image to the prioritized `site_images` queue.
    """
    headers = {"X-API-KEY": INGESTION_API_KEY}
    try:
        resp = requests.post(
            SITE_IMAGES_CLAIM_ENDPOINT,
            headers=headers,
            json={"limit": SITE_IMAGES_BATCH_SIZE},
            timeout=15,
        )
        if resp.status_code != 200:
            logger.warning(
                f"[Site Images] Claim endpoint returned HTTP {resp.status_code}: {resp.text[:300]}"
            )
            return {"status": "error", "code": resp.status_code, "enqueued": 0}
        data = resp.json()
    except Exception as exc:
        logger.warning(f"[Site Images] Failed to poll claim endpoint: {exc}")
        return {"status": "error", "error": str(exc), "enqueued": 0}

    if not data.get("enabled", False):
        logger.debug("[Site Images] Plate blur for site images is disabled on main server.")
        return {"status": "disabled", "enqueued": 0}

    items = data.get("items") or []
    if not items:
        return {"status": "empty", "enqueued": 0}

    for item in items:
        process_site_image_task.apply_async(args=[item], queue="site_images")

    logger.info(f"[Site Images] Enqueued {len(items)} site image(s) to 'site_images' queue.")
    return {"status": "enqueued", "enqueued": len(items)}


@app.task(name="tasks.process_site_image_task")
def process_site_image_task(item):
    """
    Downloads a claimed site image, runs license-plate detection/covering without
    adding a duplicate top-right watermark, and reports completion or failure
    back to the main server. Retries are handled by the server's lease/attempts
    state machine rather than Celery autoretry.
    """
    image_id = item["id"]
    image_url = item["image_url"]
    headers = {"X-API-KEY": INGESTION_API_KEY}

    job_dir = os.path.join(TEMP_IMAGE_DIR, f"site_img_{image_id}_{uuid.uuid4().hex[:8]}")
    os.makedirs(job_dir, exist_ok=True)
    raw_path = os.path.join(job_dir, "input.img")
    out_path = os.path.join(job_dir, "output.webp")

    try:
        dl_resp = requests.get(image_url, timeout=30)
        dl_resp.raise_for_status()
        with open(raw_path, "wb") as f:
            f.write(dl_resp.content)

        processed_path, meta = process_image_file(
            raw_path,
            out_path,
            logo_path=LOGO_PATH,
            apply_watermark=False,
            return_meta=True,
        )

        if meta.get("error"):
            raise RuntimeError(f"Image processing failed: {meta['error']}")

        plate_detected = bool(meta.get("plate_detected"))
        complete_url = SITE_IMAGES_COMPLETE_ENDPOINT_TEMPLATE.format(image_id=image_id)

        if plate_detected:
            if not processed_path or not os.path.exists(processed_path):
                raise RuntimeError("Plate was detected but processed output file is missing.")
            with open(processed_path, "rb") as f:
                up_resp = requests.post(
                    complete_url,
                    headers=headers,
                    data={"plate_detected": "true"},
                    files={"image": (os.path.basename(processed_path), f, "image/webp")},
                    timeout=60,
                )
            up_resp.raise_for_status()
        else:
            up_resp = requests.post(
                complete_url,
                headers=headers,
                json={"plate_detected": False},
                timeout=30,
            )
            up_resp.raise_for_status()

        logger.info(
            f"[Site Images] Completed image_id={image_id} (plate_detected={plate_detected})"
        )
        return {"status": "done", "image_id": image_id, "plate_detected": plate_detected}

    except Exception as exc:
        logger.error(f"[Site Images] Failed image_id={image_id}: {exc}")
        fail_url = SITE_IMAGES_FAIL_ENDPOINT_TEMPLATE.format(image_id=image_id)
        try:
            requests.post(
                fail_url,
                headers=headers,
                json={"error": str(exc)[:2000]},
                timeout=15,
            )
        except Exception as fail_exc:
            logger.warning(
                f"[Site Images] Failed to report error for image_id={image_id}: {fail_exc}"
            )
        return {"status": "failed", "image_id": image_id, "error": str(exc)}

    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


