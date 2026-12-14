#!/usr/bin/env python3
"""
Improved Automated Phone Image Downloader for CSV Dataset
More accurate image matching with better filtering
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
import time
import re
from urllib.parse import quote, urljoin
import json

class PhoneImageDownloader:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Referer': 'https://www.google.com/'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.cache = {}
    
    def clean_filename(self, brand, model):
        """Create safe filename"""
        filename = f"{brand}_{model}".replace(' ', '_')
        filename = re.sub(r'[<>:"/\\|?*]', '', filename)
        filename = re.sub(r'_+', '_', filename)
        return filename
    
    def is_valid_phone_image_url(self, url, brand, model):
        """Check if URL is likely a valid phone image (not logo/icon)"""
        if not url or not url.startswith('http'):
            return False
        
        url_lower = url.lower()
        
        # Exclude obvious non-phone images
        exclude_terms = [
            'logo', 'icon', 'avatar', 'button', 'banner', 
            'thumbnail_small', 'favicon', 'sprite',
            'gstatic.com/images', 'logo.png', 'logo.jpg',
            '/icons/', '/logos/', 'placeholder',
            'wikipedia/commons/thumb',  # Often logos
            'wikimedia.org/wikipedia/commons/thumb'
        ]
        
        for term in exclude_terms:
            if term in url_lower:
                return False
        
        # Must be reasonably long URL (actual images have longer paths)
        if len(url) < 60:
            return False
        
        # Check for image extension
        if not any(ext in url_lower for ext in ['.jpg', '.jpeg', '.png', '.webp']):
            # If no extension in URL, check if it's from a CDN
            if not any(cdn in url_lower for cdn in ['cdn', 'media', 'images', 'img']):
                return False
        
        return True
    
    def search_google_images_improved(self, brand, model):
        """Improved Google Images search with better query"""
        try:
            # More specific search query
            search_query = f"{brand} {model} smartphone official product image"
            search_url = f"https://www.google.com/search?q={quote(search_query)}&tbm=isch&tbs=isz:l"
            
            print(f"    Searching Google Images (improved query)...")
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Method 1: Look for image data in script tags (more reliable)
            scripts = soup.find_all('script')
            for script in scripts:
                if script.string and 'AF_initDataCallback' in script.string:
                    # Try to extract image URLs from data
                    matches = re.findall(r'https://[^"]+?\.(?:jpg|jpeg|png|webp)', script.string)
                    for url in matches[:10]:
                        if self.is_valid_phone_image_url(url, brand, model):
                            if 'encrypted' not in url:  # Avoid encrypted thumbnail URLs
                                return url
            
            # Method 2: Check img tags
            img_tags = soup.find_all('img')
            for img in img_tags[1:8]:  # Skip Google logo, check next images
                src = img.get('src', '')
                if self.is_valid_phone_image_url(src, brand, model):
                    return src
            
            return None
        except Exception as e:
            print(f"    ✗ Google error: {e}")
            return None
    
    def search_bing_images_improved(self, brand, model):
        """Improved Bing search"""
        try:
            search_query = f"{brand} {model} smartphone"
            search_url = f"https://www.bing.com/images/search?q={quote(search_query)}&qft=+filterui:imagesize-large&first=1"
            
            print(f"    Searching Bing Images...")
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for media URLs in data attributes
            img_containers = soup.find_all('a', {'class': 'iusc'})
            for container in img_containers[:5]:
                m_attr = container.get('m', '')
                if m_attr:
                    try:
                        data = json.loads(m_attr)
                        if 'murl' in data:
                            url = data['murl']
                            if self.is_valid_phone_image_url(url, brand, model):
                                return url
                    except:
                        pass
            
            # Fallback: regular img tags
            img_tags = soup.find_all('img', {'class': 'mimg'})
            for img in img_tags[:5]:
                src = img.get('src', '')
                if self.is_valid_phone_image_url(src, brand, model):
                    return src
            
            return None
        except Exception as e:
            print(f"    ✗ Bing error: {e}")
            return None
    
    def search_gsmarena(self, brand, model):
        """Try to get image from GSMArena (phone-specific database)"""
        try:
            print(f"    Searching GSMArena...")
            
            # Search for the phone
            search_query = f"{brand} {model}"
            search_url = f"https://www.gsmarena.com/res.php3?sSearch={quote(search_query)}"
            
            response = self.session.get(search_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find first phone result
            phone_links = soup.find_all('a', href=re.compile(r'\.php$'))
            for link in phone_links[:3]:
                phone_url = urljoin('https://www.gsmarena.com/', link.get('href'))
                
                # Get phone detail page
                detail_response = self.session.get(phone_url, timeout=15)
                detail_soup = BeautifulSoup(detail_response.content, 'html.parser')
                
                # Find main phone image
                main_img = detail_soup.find('div', {'class': 'specs-photo-main'})
                if main_img:
                    img = main_img.find('img')
                    if img and img.get('src'):
                        img_url = urljoin('https://www.gsmarena.com/', img['src'])
                        # GSMArena uses high-quality images
                        return img_url.replace('thumb', 'bigpic')  # Get full size
                
                time.sleep(1)  # Be nice to GSMArena
            
            return None
        except Exception as e:
            print(f"    ✗ GSMArena error: {e}")
            return None
    
    def validate_image_content(self, filepath, min_size=5000):
        """Validate that downloaded file is a proper image"""
        try:
            file_size = os.path.getsize(filepath)
            
            # Check minimum size
            if file_size < min_size:
                return False, f"Too small ({file_size} bytes)"
            
            # Check if it's actually an image by reading header
            with open(filepath, 'rb') as f:
                header = f.read(12)
                
                # Check for common image formats
                is_jpeg = header.startswith(b'\xff\xd8\xff')
                is_png = header.startswith(b'\x89PNG')
                is_webp = b'WEBP' in header
                
                if not (is_jpeg or is_png or is_webp):
                    return False, "Not a valid image format"
            
            return True, "Valid"
            
        except Exception as e:
            return False, str(e)
    
    def download_image(self, image_url, filepath):
        """Download image from URL with validation"""
        try:
            if not image_url or image_url.startswith('data:'):
                return False
            
            print(f"    Downloading: {image_url[:70]}...")
            response = self.session.get(image_url, timeout=20, stream=True)
            response.raise_for_status()
            
            # Check content type
            content_type = response.headers.get('content-type', '').lower()
            if 'image' not in content_type and 'octet-stream' not in content_type:
                print(f"    ✗ Not an image (type: {content_type})")
                return False
            
            # Download
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Validate
            is_valid, reason = self.validate_image_content(filepath)
            
            if not is_valid:
                print(f"    ✗ Invalid image: {reason}")
                os.remove(filepath)
                return False
            
            file_size = os.path.getsize(filepath)
            print(f"    ✓ Downloaded ({file_size:,} bytes)")
            return True
            
        except Exception as e:
            print(f"    ✗ Download error: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
    
    def get_image_for_phone(self, brand, model, output_dir):
        """Get image for a specific phone model with multiple sources"""
        # Check cache
        cache_key = f"{brand}_{model}"
        if cache_key in self.cache:
            print(f"  ⭐ Using cached image")
            return self.cache[cache_key]
        
        # Check if already downloaded
        filename = self.clean_filename(brand, model)
        filepath = os.path.join(output_dir, f"{filename}.jpg")
        
        if os.path.exists(filepath):
            print(f"  ⭐ Image already exists")
            self.cache[cache_key] = filepath
            return filepath
        
        # Try multiple sources in order of reliability
        image_url = None
        
        # 1. GSMArena - most reliable for phones
        image_url = self.search_gsmarena(brand, model)
        
        # 2. Google Images with improved search
        if not image_url:
            image_url = self.search_google_images_improved(brand, model)
        
        # 3. Bing as backup
        if not image_url:
            image_url = self.search_bing_images_improved(brand, model)
        
        # Download if found
        if image_url:
            success = self.download_image(image_url, filepath)
            if success:
                self.cache[cache_key] = filepath
                return filepath
        
        print(f"  ✗ No valid image found")
        return None
    
    def process_csv(self, csv_file, output_dir='phone_images', delay=3):
        """Process entire CSV and download images"""
        print("""
╔══════════════════════════════════════════════════════════════════╗
║     Improved Phone Image Downloader v2.0                         ║
║     - Better search queries                                      ║
║     - GSMArena integration                                       ║
║     - Logo/icon filtering                                        ║
╚══════════════════════════════════════════════════════════════════╝
        """)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Read CSV
        print(f"📄 Reading: {csv_file}")
        df = pd.read_csv(csv_file)
        
        print(f"📊 Total rows: {len(df)}")
        
        # Get unique phone models
        unique_phones = df[['Brand', 'Model']].drop_duplicates()
        print(f"📱 Unique phone models: {len(unique_phones)}")
        
        print(f"\n⏳ Starting download with {delay}s delay between requests...")
        print("="*70)
        
        # Download images
        stats = {'success': 0, 'failed': 0}
        
        for idx, row in unique_phones.iterrows():
            brand = row['Brand']
            model = row['Model']
            
            print(f"\n[{idx + 1}/{len(unique_phones)}] {brand} {model}")
            
            # Get/download image
            image_path = self.get_image_for_phone(brand, model, output_dir)
            
            if image_path:
                # Update all rows with this brand/model
                mask = (df['Brand'] == brand) & (df['Model'] == model)
                df.loc[mask, 'Images'] = image_path
                stats['success'] += 1
            else:
                stats['failed'] += 1
            
            # Progress
            success_rate = (stats['success'] / (idx + 1)) * 100
            print(f"📊 Progress: ✓{stats['success']} | ✗{stats['failed']} | Success Rate: {success_rate:.1f}%")
            
            # Save progress periodically
            if (idx + 1) % 10 == 0:
                print("💾 Saving progress...")
                df.to_csv(csv_file.replace('.csv', '_updated.csv'), index=False)
            
            # Rate limiting (longer delay for GSMArena)
            if idx < len(unique_phones) - 1:
                time.sleep(delay)
        
        # Save final result
        output_csv = csv_file.replace('.csv', '_updated.csv')
        df.to_csv(output_csv, index=False)
        
        print("\n" + "="*70)
        print("✅ COMPLETE!")
        print("="*70)
        print(f"✓ Successfully downloaded: {stats['success']}")
        print(f"✗ Failed: {stats['failed']}")
        print(f"📈 Success rate: {(stats['success']/len(unique_phones)*100):.1f}%")
        print(f"\n📁 Images saved to: {output_dir}/")
        print(f"📄 Updated CSV: {output_csv}")
        print("="*70)
        
        return df

def main():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║           Improved Phone Image Downloader v2.0                   ║
║                                                                  ║
║  Improvements:                                                   ║
║  ✓ More specific search queries (avoids fruit/logo images)      ║
║  ✓ GSMArena integration (phone-specific database)               ║
║  ✓ Better image validation                                      ║
║  ✓ Logo/icon filtering                                          ║
║  ✓ Larger minimum file size                                     ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # Configuration
    csv_file = 'smartphones.csv'
    output_dir = 'phone_images'
    delay = 3  # Longer delay for better results
    
    # Check if file exists
    if not os.path.exists(csv_file):
        print(f"❌ Error: {csv_file} not found!")
        print(f"\n💡 Make sure your CSV file is named '{csv_file}' or update the csv_file variable")
        input("\nPress Enter to exit...")
        return
    
    # Show config
    print(f"📄 Input CSV: {csv_file}")
    print(f"📁 Images folder: {output_dir}/")
    print(f"⏱️  Delay: {delay}s (slower but more accurate)")
    print(f"\n💡 TIP: Delete any incorrect images from {output_dir}/ and re-run")
    print(f"    The script will skip existing images and only download missing ones\n")
    
    response = input("Continue? (yes/no): ").lower()
    if response not in ['yes', 'y']:
        print("Cancelled.")
        return
    
    # Process
    downloader = PhoneImageDownloader()
    
    try:
        downloader.process_csv(csv_file, output_dir, delay)
        print("\n✅ All done! Check smartphone_updated.csv")
    except KeyboardInterrupt:
        print("\n\n⚠️  Stopped by user")
        print("💾 Progress saved to smartphone_updated.csv")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()