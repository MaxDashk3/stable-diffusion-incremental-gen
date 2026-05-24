import React, { useState, useEffect } from 'react';
import ControlPanel from './components/ControlPanel';
import MainViewer from './components/MainViewer';
import GallerySidebar from './components/GallerySidebar';

function App() {
  const [models, setModels] = useState([]);
  const [vaes, setVaes] = useState([]);
  const [availableFactors, setAvailableFactors] = useState([]);
  const [selectedImage, setSelectedImage] = useState(null);
  const [galleryTicket, setGalleryTicket] = useState(0);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const mRes = await fetch('http://127.0.0.1:8000/models');
        const mData = await mRes.json();
        setModels(mData.models);

        const vRes = await fetch('http://127.0.0.1:8000/vaes');
        const vData = await vRes.json();
        setVaes(vData.vaes);

        const uRes = await fetch('http://127.0.0.1:8000/upscalers');
        const uData = await uRes.json();
        setAvailableFactors(uData.upscalers || []);
      } catch (e) {
        console.error("Initialization error:", e);
      }
    };
    fetchData();
  }, []);

  const handleGenerationComplete = () => {
    setGalleryTicket(prev => prev + 1);
  }

  return (
    <div className="app-container">
      <ControlPanel
        models={models}
        vaes={vaes}
        onGenerationComplete={handleGenerationComplete}
        availableFactors={availableFactors} />
      <MainViewer imageUrl={selectedImage} />
      <GallerySidebar
        refreshTrigger={galleryTicket}
        onSelectImage={setSelectedImage}
        autoLoadNewest={galleryTicket > 0} />
    </div>
  );
}

export default App;