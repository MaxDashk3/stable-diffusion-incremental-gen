import React, { useState, useEffect } from 'react';

export default function GallerySidebar({ refreshTrigger, onSelectImage, autoLoadNewest }) {
  const [images, setImages] = useState([]);
  const [loading, setLoading] = useState(true);

  const fetchGallery = async () => {
    try {
      const response = await fetch('http://127.0.0.1:8000/gallery');
      const data = await response.json();
      const fetchedImages = data.images || [];
      
      setImages(fetchedImages);
      if (autoLoadNewest && fetchedImages.length > 0) {
        onSelectImage(fetchedImages[0]);
      }
    } catch (error) {
      console.error("Failed to load gallery:", error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchGallery();
  }, [refreshTrigger]);

  return (
    <div className="sidebar right">
      <h2>Generations</h2>
      {loading ? (
        <p style={{ opacity: 0.5 }}>Loading history...</p>
      ) : images.length === 0 ? (
        <div className="empty-gallery">No images generated yet.</div>
      ) : (
        <div className="gallery-grid">
          {images.map((imgUrl, index) => (
            <div 
              key={index} 
              className="gallery-item"
              onClick={() => onSelectImage(imgUrl)}
            >
              <img src={imgUrl} alt={`Generation ${index}`} />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}