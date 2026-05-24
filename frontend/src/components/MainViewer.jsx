import React, { useState, useEffect } from 'react';

export default function MainViewer({ imageUrl }) {
  const [showModal, setShowModal] = useState(false);
  const [metadata, setMetadata] = useState(null);
  const [loadingMeta, setLoadingMeta] = useState(false);
  const [imageLoading, setImageLoading] = useState(false);

  useEffect(() => {
    if (imageUrl) {
      setImageLoading(true);
    }
  }, [imageUrl]);

  const getFilename = (url) => {
    if (!url) return '';
    const parts = url.split('/');
    return parts[parts.length - 1];
  };

  const filename = getFilename(imageUrl);

  useEffect(() => {
    if (!showModal || !filename) return;

    const fetchMetadata = async () => {
      setLoadingMeta(true);
      try {
        const response = await fetch(`http://127.0.0.1:8000/metadata/${filename}`);
        const data = await response.json();
        setMetadata(data.metadata || data);
      } catch (error) {
        console.error("Failed to fetch image metadata:", error);
        setMetadata({ error: "Could not retrieve metadata." });
      } finally {
        setLoadingMeta(false);
      }
    };

    fetchMetadata();
  }, [showModal, filename]);

  return (
    <div className="main-viewer">
      {imageUrl ? (
        <div className="viewer-container" style={{ position: 'relative' }}>

          {imageLoading && (
            <div style={{
              position: 'absolute',
              color: '#6366f1',
              fontSize: '14px',
              fontWeight: '500',
              letterSpacing: '1px',
              textTransform: 'uppercase'
            }}>
              Loading Image Data...
            </div>
          )}

          <img
            src={imageUrl}
            alt="AI Generation"
            className="display-image"
            style={{ opacity: imageLoading ? 0 : 1, transition: 'opacity 0.3s ease-in-out' }}
            onLoad={() => setImageLoading(false)}
          />

          {!imageLoading && (
            <button
              className="metadata-trigger-btn"
              onClick={() => setShowModal(true)}
            >
              View Metadata
            </button>
          )}
        </div>
      ) : (
        <h1 style={{ opacity: 0.1, letterSpacing: '2px' }}>NO IMAGE SELECTED</h1>
      )}

      {showModal && (
        <div className="modal-overlay" onClick={() => setShowModal(false)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <button className="close-modal-btn" onClick={() => setShowModal(false)}>×</button>

            <h3>Generation Parameters</h3>

            {loadingMeta ? (
              <p style={{ opacity: 0.5 }}>Reading embedded generation data...</p>
            ) : (
              <div className="metadata-display">
                {metadata ? JSON.stringify(metadata, null, 2) : "No metadata found."}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}