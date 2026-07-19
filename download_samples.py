import urllib.request

def download():
    content_url = "https://picsum.photos/400/400"
    style_url = "https://picsum.photos/400/400"
    
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    try:
        print("Downloading content.jpg...")
        req = urllib.request.Request(content_url, headers=headers)
        with urllib.request.urlopen(req) as response, open("content.jpg", "wb") as out_file:
            out_file.write(response.read())
            
        print("Downloading style.jpg...")
        req = urllib.request.Request(style_url, headers=headers)
        with urllib.request.urlopen(req) as response, open("style.jpg", "wb") as out_file:
            out_file.write(response.read())
            
        print("Downloads complete.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    download()
