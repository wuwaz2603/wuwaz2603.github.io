#!/usr/bin/env python3
"""
Enhanced Phone Image Downloader v3.1 - FIXED
- Fixed GSMArena selectors
- Better error handling for 403/404 errors
- Relaxed validation rules
- Added retry mechanism
- Better header rotation
"""

import os
import re
import time
import random
from io import BytesIO
from urllib.parse import quote

import requests
import pandas as pd
from bs4 import BeautifulSoup
from PIL import Image, ImageStat


class PhoneImageDownloader:
    def __init__(self, output_dir="phone_images"):
        self.output_dir = output_dir
        self.cache = {}
        self.existing_images = self._scan_existing_images()
        
        # Rotate user agents to avoid blocking
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ]

    def _get_session(self):
        """Create new session with rotated headers"""
        session = requests.Session()
        session.headers.update({
            "User-Agent": random.choice(self.user_agents),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1"
        })
        return session

    def _scan_existing_images(self):
        """Scan output directory for existing images"""
        existing = set()
        if os.path.exists(self.output_dir):
            for file in os.listdir(self.output_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    name = os.path.splitext(file)[0]
                    existing.add(name.lower())
        print(f"📁 Found {len(existing)} existing images in {self.output_dir}/")
        return existing

    def clean_filename(self, brand, model):
        """Create safe filename from brand and model"""
        filename = f"{brand}_{model}".replace(" ", "_")
        filename = re.sub(r'[<>:"/\\|?*]', "", filename)
        filename = re.sub(r"_+", "_", filename)
        return filename.strip("_")

    def normalize_query(self, brand, model):
        """Fix common cases where Brand+Model is too vague"""
        b = str(brand).strip()
        m = str(model).strip()

        if b.lower() == "apple":
            if "iphone" not in m.lower() and "ipad" not in m.lower():
                if re.search(r'\d+|pro|max|plus|mini|se', m.lower()):
                    m = f"iPhone {m}"
        elif b.lower() == "samsung":
            if "galaxy" not in m.lower():
                if re.search(r'\b(s|a|m|z|note|fold|flip)\s*\d|\b\d{2}\b', m.lower()):
                    m = f"Galaxy {m}"
        elif b.lower() == "xiaomi":
            if re.search(r'^(note|[0-9])', m.lower()) and "redmi" not in m.lower() and "mi" not in m.lower():
                m = f"Redmi {m}"
        elif b.lower() == "google":
            if "pixel" not in m.lower() and re.search(r'\d', m):
                m = f"Pixel {m}"
        elif b.lower() == "oneplus":
            if not m.lower().startswith("oneplus"):
                m = f"OnePlus {m}"

        return b, m

    def image_already_exists(self, brand, model):
        """Check if image already exists for this phone"""
        filename_base = self.clean_filename(brand, model).lower()
        return filename_base in self.existing_images

    def looks_like_bad_image(self, image: Image.Image) -> tuple[bool, str]:
        """Reject obvious non-phone images - RELAXED rules"""
        w, h = image.size
        
        # Too small (relaxed from 200 to 150)
        if w < 150 or h < 150:
            return True, f"too small ({w}x{h})"

        # Weird aspect ratios (phones are usually portrait or square-ish)
        aspect = w / h if h else 999
        if aspect < 0.25 or aspect > 4.0:  # More permissive
            return True, f"unusual aspect ratio ({aspect:.2f})"

        # RELAXED: Detail check (reduced from 15 to 10)
        gray = image.convert("L")
        stat = ImageStat.Stat(gray)
        stddev = stat.stddev[0] if stat.stddev else 0
        if stddev < 10:  # More permissive
            return True, f"low detail/variance ({stddev:.1f})"

        # RELAXED: Color check (reduced from 100 to 50)
        colors = image.getcolors(maxcolors=256*256)
        if colors and len(colors) < 50:  # More permissive
            return True, f"too few colors ({len(colors)})"

        return False, "OK"

    def download_image_to_jpg(self, image_url, filepath, source_name="") -> tuple[bool, str]:
        """Download and validate image with retry"""
        max_retries = 3
        
        for attempt in range(max_retries):
            try:
                if not image_url or image_url.startswith("data:"):
                    return False, "Invalid URL"

                print(f"    Downloading from {source_name}: {image_url[:70]}...")
                
                session = self._get_session()
                r = session.get(image_url, timeout=25, allow_redirects=True)
                r.raise_for_status()

                content_type = r.headers.get("content-type", "").lower()
                if "image" not in content_type and "octet-stream" not in content_type:
                    return False, f"Not an image (type: {content_type})"

                # Validate by opening
                img = Image.open(BytesIO(r.content))
                img = img.convert("RGB")

                # Check if bad image
                is_bad, reason = self.looks_like_bad_image(img)
                if is_bad:
                    return False, f"Rejected: {reason}"

                # Save image
                os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else self.output_dir, exist_ok=True)
                img.save(filepath, format="JPEG", quality=95)

                size = os.path.getsize(filepath)
                if size < 5000:  # Reduced from 8000
                    os.remove(filepath)
                    return False, f"Too small on disk ({size} bytes)"

                print(f"    ✓ Saved ({size:,} bytes)")
                return True, "Success"

            except requests.exceptions.HTTPError as e:
                if attempt < max_retries - 1 and e.response.status_code in [403, 429]:
                    print(f"    ⚠️ {e.response.status_code} error, retrying in {(attempt+1)*2}s...")
                    time.sleep((attempt + 1) * 2)
                    continue
                return False, f"HTTP {e.response.status_code}"
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1)
                    continue
                if os.path.exists(filepath):
                    os.remove(filepath)
                return False, str(e)[:100]
        
        return False, "Max retries exceeded"

    def gsmarena_find_phone_page(self, brand, model):
        """Search GSMArena - FIXED selectors"""
        try:
            q = f"{brand} {model}"
            url = f"https://www.gsmarena.com/res.php3?sSearch={quote(q)}"
            print("    🔍 GSMArena search...")
            
            session = self._get_session()
            r = session.get(url, timeout=20)
            r.raise_for_status()

            soup = BeautifulSoup(r.text, "html.parser")
            
            # FIXED: Try multiple selectors
            results = soup.select("div.makers ul li a")
            if not results:
                results = soup.select("div.section-body a")
            if not results:
                results = soup.select("a[href*='.php']")
            
            if not results:
                print("    ✗ No GSMArena results")
                return None

            # Score results by token matching
            model_tokens = [t.lower() for t in re.split(r"[\s\-_]+", model) if t.strip()]
            best = None
            best_score = -1

            for a in results[:10]:
                href = a.get("href", "")
                if not href or "res.php3" in href or "compare" in href:
                    continue
                    
                name = a.get_text(" ", strip=True).lower()
                score = sum(1 for t in model_tokens if t in name)
                if score > best_score:
                    best_score = score
                    best = a

            if not best or best_score == 0:
                print("    ✗ No good matches")
                return None

            href = best.get("href")
            if not href:
                return None
                
            phone_url = "https://www.gsmarena.com/" + href.lstrip("/")
            phone_name = best.get_text(strip=True)
            print(f"    ✓ Found: {phone_name}")
            return phone_url

        except Exception as e:
            print(f"    ✗ GSMArena error: {str(e)[:50]}")
            return None

    def gsmarena_get_image_url(self, phone_page_url):
        """Extract main phone image from GSMArena page"""
        try:
            session = self._get_session()
            r = session.get(phone_page_url, timeout=20)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")

            # Try multiple methods
            # Method 1: og:image
            og = soup.select_one('meta[property="og:image"]')
            if og and og.get("content"):
                img_url = og["content"]
                print(f"    ✓ Got OG image")
                return img_url

            # Method 2: main specs photo
            img = soup.select_one("div.specs-photo-main img")
            if img and img.get("src"):
                src = img["src"]
                if src.startswith("//"):
                    src = "https:" + src
                elif src.startswith("/"):
                    src = "https://www.gsmarena.com" + src
                print(f"    ✓ Got specs photo")
                return src

            # Method 3: Any large image in specs area
            imgs = soup.select("img.phone-img, img[alt*='phone'], img[alt*='Phone']")
            for img in imgs:
                src = img.get("src", "")
                if src and ("thumb" not in src.lower() or "big" in src.lower()):
                    if src.startswith("//"):
                        src = "https:" + src
                    elif src.startswith("/"):
                        src = "https://www.gsmarena.com" + src
                    print(f"    ✓ Got image")
                    return src

            return None

        except Exception as e:
            print(f"    ✗ GSMArena parse error: {str(e)[:50]}")
            return None

    def search_bing_images(self, brand, model):
        """Bing image search"""
        try:
            q = f'{brand} {model} smartphone official -logo -icon -wallpaper'
            url = f"https://www.bing.com/images/search?q={quote(q)}&qft=+filterui:imagesize-large"
            print("    🔍 Bing Images search...")
            
            session = self._get_session()
            r = session.get(url, timeout=20)
            r.raise_for_status()

            soup = BeautifulSoup(r.text, "html.parser")

            # Extract from JSON in 'm' attribute
            for a in soup.select("a.iusc")[:20]:
                m = a.get("m", "")
                murl_match = re.search(r'"murl":"(.*?)"', m)
                if murl_match:
                    img_url = murl_match.group(1).replace("\\/", "/")
                    
                    # URL-based filtering
                    low = img_url.lower()
                    bad_terms = ["logo", "icon", "svg", "favicon"]
                    if any(bad in low for bad in bad_terms):
                        continue
                        
                    print(f"    ✓ Found Bing image")
                    return img_url

            print("    ✗ No suitable Bing images")
            return None

        except Exception as e:
            print(f"    ✗ Bing error: {str(e)[:50]}")
            return None

    def search_google_images(self, brand, model):
        """Google Images search as fallback"""
        try:
            q = f'{brand} {model} smartphone'
            url = f"https://www.google.com/search?q={quote(q)}&tbm=isch&tbs=isz:l"
            print("    🔍 Google Images search...")
            
            session = self._get_session()
            session.headers['Referer'] = 'https://www.google.com/'
            r = session.get(url, timeout=20)
            r.raise_for_status()

            # Extract image URLs from page
            img_urls = re.findall(r'https://[^"\']+?\.(?:jpg|jpeg|png|webp)', r.text)
            
            for img_url in img_urls[:15]:
                if len(img_url) > 80:  # Real images have long URLs
                    low = img_url.lower()
                    if not any(bad in low for bad in ["logo", "icon", "gstatic", "encrypted"]):
                        print(f"    ✓ Found Google image")
                        return img_url

            print("    ✗ No suitable Google images")
            return None

        except Exception as e:
            print(f"    ✗ Google error: {str(e)[:50]}")
            return None

    def get_image_for_phone(self, brand, model):
        """Get image for phone from multiple sources with fallback"""
        brand, model = self.normalize_query(brand, model)

        # Check if already exists
        if self.image_already_exists(brand, model):
            filename = self.clean_filename(brand, model)
            filepath = os.path.join(self.output_dir, f"{filename}.jpg")
            print("  ⭐ Image already exists, skipping")
            return filepath

        filename = self.clean_filename(brand, model)
        filepath = os.path.join(self.output_dir, f"{filename}.jpg")

        # Try multiple sources
        sources = [
            ("GSMArena", self._try_gsmarena),
            ("Bing", self._try_bing),
            ("Google", self._try_google),
        ]

        for source_name, source_func in sources:
            try:
                img_url = source_func(brand, model)
                if img_url:
                    success, msg = self.download_image_to_jpg(img_url, filepath, source_name)
                    if success:
                        self.existing_images.add(filename.lower())
                        return filepath
                    else:
                        print(f"    ✗ Download failed: {msg}")
                
                time.sleep(0.5)
                
            except Exception as e:
                print(f"    ✗ {source_name} exception: {str(e)[:50]}")
                continue

        print("  ✗ All sources failed")
        return None

    def _try_gsmarena(self, brand, model):
        page = self.gsmarena_find_phone_page(brand, model)
        if page:
            return self.gsmarena_get_image_url(page)
        return None

    def _try_bing(self, brand, model):
        return self.search_bing_images(brand, model)

    def _try_google(self, brand, model):
        return self.search_google_images(brand, model)

    def process_csv(self, csv_file, delay=2.0, save_every=10):
        """Process CSV and download missing images"""
        print("\n" + "="*70)
        print("  📱 Enhanced Phone Image Downloader v3.1 - FIXED")
        print("="*70)

        os.makedirs(self.output_dir, exist_ok=True)

        print(f"\n📄 Reading: {csv_file}")
        df = pd.read_csv(csv_file)

        if "Images" not in df.columns:
            df["Images"] = ""

        unique_phones = df[["Brand", "Model"]].drop_duplicates()
        total = len(unique_phones)
        
        print(f"📊 Total unique phones: {total}")

        phones_to_download = []
        for _, row in unique_phones.iterrows():
            if not self.image_already_exists(row["Brand"], row["Model"]):
                phones_to_download.append(row)
        
        phones_to_download = pd.DataFrame(phones_to_download)
        needed = len(phones_to_download)
        
        print(f"✅ Already have images: {total - needed}")
        print(f"🔍 Need to download: {needed}")
        
        if needed == 0:
            print("\n🎉 All images already downloaded!")
            return df

        print(f"\n⏳ Starting download with {delay}s delay...")
        print("="*70)

        stats = {"success": 0, "failed": 0, "skipped": total - needed}

        for i, (_, row) in enumerate(phones_to_download.iterrows(), start=1):
            brand = row["Brand"]
            model = row["Model"]

            print(f"\n[{i}/{needed}] {brand} {model}")
            image_path = self.get_image_for_phone(brand, model)

            if image_path:
                mask = (df["Brand"] == brand) & (df["Model"] == model)
                df.loc[mask, "Images"] = image_path
                stats["success"] += 1
            else:
                stats["failed"] += 1

            done = stats["success"] + stats["failed"]
            success_rate = (stats["success"] / done * 100) if done > 0 else 0
            print(f"📊 Progress: ✓{stats['success']} | ✗{stats['failed']} | ⭐{stats['skipped']} | Rate: {success_rate:.1f}%")

            if i % save_every == 0:
                out = csv_file.replace(".csv", "_updated.csv")
                print(f"💾 Saving progress -> {out}")
                df.to_csv(out, index=False)

            if i < needed:
                time.sleep(delay)

        out = csv_file.replace(".csv", "_updated.csv")
        df.to_csv(out, index=False)

        print("\n" + "="*70)
        print("  ✅ DOWNLOAD COMPLETE")
        print("="*70)
        print(f"✓ Successfully downloaded: {stats['success']}")
        print(f"✗ Failed: {stats['failed']}")
        print(f"⭐ Already had: {stats['skipped']}")
        if needed > 0:
            print(f"📈 New download success rate: {(stats['success']/needed*100):.1f}%")
        print(f"\n📁 Images folder: {self.output_dir}/")
        print(f"📄 Updated CSV: {out}")
        print("="*70 + "\n")

        return df


def main():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║        Enhanced Phone Image Downloader v3.1 - FIXED             ║
║                                                                  ║
║  🔧 FIXES:                                                       ║
║  • Fixed GSMArena selectors                                     ║
║  • Relaxed image validation rules                               ║
║  • Added retry mechanism for 403/429 errors                     ║
║  • Better header rotation                                       ║
║  • Added Google Images as backup                                ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    csv_file = "smartphones.csv"
    output_dir = "phone_images"
    delay = 3.0  # Increased delay to avoid rate limiting

    if not os.path.exists(csv_file):
        print(f"❌ Error: {csv_file} not found!")
        input("\nPress Enter to exit...")
        return

    print(f"📄 Input CSV: {csv_file}")
    print(f"📁 Images folder: {output_dir}/")
    print(f"⏱️  Delay between requests: {delay}s")
    print(f"\n💡 TIP: Script will automatically skip existing images\n")

    response = input("Continue? (yes/no): ").lower()
    if response not in ["yes", "y"]:
        print("Cancelled.")
        return

    downloader = PhoneImageDownloader(output_dir=output_dir)
    
    try:
        downloader.process_csv(csv_file, delay=delay)
        print("✅ All done! Check the updated CSV and images folder.")
    except KeyboardInterrupt:
        print("\n\n⚠️  Stopped by user")
        print("💾 Progress has been saved")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

    input("\nPress Enter to exit...")


if __name__ == "__main__":
    main()