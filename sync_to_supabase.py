import os
import glob
import uuid
import config
from supabase import create_client, Client

# Supabase Credentials
SUPABASE_URL = "https://ldtpspbarkvolculmxqq.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImxkdHBzcGJhcmt2b2xjdWxteHFxIiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODYwOTMyMDcsImV4cCI6MjEwMTY2OTIwN30.ZTl-GF7YmjLa42kHrX_xliW2fzSjO7zTuqZdcxycQ4s"

# Exact Bucket Names
RAW_BUCKET = "raw_images"
DETECT_BUCKET = "detected_images"

# Initialize Supabase Client
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

def upload_image(bucket_name: str, local_path: str, remote_filename: str) -> str:
    """Uploads an image to the specified Supabase bucket and returns its public URL."""
    with open(local_path, "rb") as f:
        supabase.storage.from_(bucket_name).upload(
            file=f,
            path=remote_filename,
            file_options={"content-type": "image/jpeg", "x-upsert": "true"}
        )
    return supabase.storage.from_(bucket_name).get_public_url(remote_filename)

def sync_folders():
    print("🚀 Starting sync from local folders to Supabase...")

    # Folder Paths
    raw_dir = os.path.join(os.getcwd(), "captured_images")
    detect_dir = os.path.join(os.getcwd(), "detections")

    # Get all raw images from captured_images/
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.jpg")))

    if not raw_files:
        print("📁 No raw images found in captured_images/")
        return

    for raw_path in raw_files:
        filename = os.path.basename(raw_path)
        
        # Match corresponding detection image if it exists: cap_... -> det_...
        det_filename = filename.replace("cap_", "det_")
        det_path = os.path.join(detect_dir, det_filename)

        has_detection = os.path.exists(det_path)
        event_id = str(uuid.uuid4())

        try:
            # 1. Upload raw image from captured_images/ -> raw_images bucket
            print(f"⬆️ [captured_images] Uploading {filename} to '{RAW_BUCKET}'...")
            raw_url = upload_image(RAW_BUCKET, raw_path, filename)

            det_url = None
            # 2. Upload detected image from detections/ -> detected_images bucket
            if has_detection:
                print(f"🎯 [detections] Uploading {det_filename} to '{DETECT_BUCKET}'...")
                det_url = upload_image(DETECT_BUCKET, det_path, det_filename)

            # 3. Insert record into Supabase 'detections' table
            db_record = {
                "event_id": event_id,
                "raw_image_url": raw_url,
                "detected_image_url": det_url,
                "has_detections": has_detection,
                "detection_count": 1 if has_detection else 0
            }

            supabase.table("detections").insert(db_record).execute()
            print(f"✅ Successfully synced {filename} to Supabase!\n")

        except Exception as e:
            print(f"❌ Error syncing {filename}: {e}\n")

if __name__ == "__main__":
    sync_folders()