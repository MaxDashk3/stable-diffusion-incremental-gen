import React, { useState, useEffect } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

export default function ControlPanel({ models, vaes, availableFactors, onGenerationComplete }) {
    const [prompt, setPrompt] = useState("");
    const [negativePrompt, setNegativePrompt] = useState("");
    const [selectedModel, setSelectedModel] = useState("");
    const [selectedVae, setSelectedVae] = useState("");
    const [steps, setSteps] = useState(20);
    const [guidance, setGuidance] = useState(7.5);
    const [batch, setBatch] = useState(1);
    const [width, setWidth] = useState(512);
    const [height, setHeight] = useState(512);
    const [selectedFactor, setSelectedFactor] = useState("");
    const [saveIntermediates, setSaveIntermediates] = useState(false);
    const [seed, setSeed] = useState();
    const [useRandomSeed, setUseRandomSeed] = useState(true);
    const [upscaleStartStep, setUpscaleStartStep] = useState(1)
    const [upscaleNoise, setUpscaleNoise] = useState(0.35)
    const [sharpening, setSharpening] = useState(0.02)
    const [clipSkip, setClipSkip] = useState(0)

    const [upscaleCalc, setUpscaleCalc] = useState(null);
    const [upscaleSchedule, setUpscaleSchedule] = useState(null);
    const [timestepsData, setTimestepsData] = useState([]);
    const [isCalculating, setIsCalculating] = useState(false);

    const [progress, setProgress] = useState(0);
    const [status, setStatus] = useState("idle");
    const [queueCount, setQueueCount] = useState(0);

    useEffect(() => {
        if (models && models.length > 0) {
            setSelectedModel(models[0]);
        }
    }, [models]);

    useEffect(() => {
        if (!selectedFactor) {
            setUpscaleCalc(null);
            setUpscaleSchedule(null);
            return;
        }

        const fetchUpscaleData = async () => {
            setIsCalculating(true);
            try {
                const payload = {
                    target_res: [width, height],
                    total_steps: steps,
                    factor: Number(selectedFactor),
                    upscale_start_step: upscaleStartStep,
                    noise_amount: upscaleNoise
                };

                const response = await fetch('http://127.0.0.1:8000/upscale-info', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await response.json();
                setUpscaleCalc(data.calculation);
                setUpscaleSchedule(data.schedule);
                if (data.timesteps) {
                    const formattedData = data.timesteps.map((val, index) => ({
                        step: index + 1,
                        noiseLevel: Math.round(val)
                    }));
                    setTimestepsData(formattedData);
                }

            } catch (error) {
                console.error("Failed to fetch upscale math:", error);
            } finally {
                setIsCalculating(false);
            }
        };

        const timeoutId = setTimeout(() => {
            fetchUpscaleData();
        }, 300);

        return () => clearTimeout(timeoutId);
    }, [width, height, selectedFactor, steps, upscaleStartStep, upscaleNoise]);

    const handleGenerateClick = async () => {
        if (!selectedModel) {
            alert("Please select a base model first!");
            return;
        }

        setStatus("generating");
        let processedImagesCount = 0;

        const pollInterval = setInterval(async () => {
            try {
                const response = await fetch('http://127.0.0.1:8000/progress');
                const data = await response.json();

                setStatus(data.status);
                setProgress(data.percentage);
                setQueueCount(data.images_in_queue);

                if (data.completed_files && data.completed_files.length > processedImagesCount) {
                    processedImagesCount = data.completed_files.length;

                    onGenerationComplete();
                }

                if (data.status === "finished") {
                    clearInterval(pollInterval);
                    setStatus("idle");
                }
            } catch (err) {
                console.error("Error polling progress:", err);
            }
        }, 500);

        try {
            const payload = {
                prompt,
                negative_prompt: negativePrompt,
                model_file: selectedModel,
                vae_file: selectedVae || null,
                num_inference_steps: steps,
                guidance_scale: guidance,
                target_res: [width, height],
                save_intermediates: saveIntermediates,
                seed: useRandomSeed ? null : seed,
                batch: batch,
                clip_skip: clipSkip,
                upscale_factor: selectedFactor ? Number(selectedFactor) : null,
                upscale_start_step: selectedFactor ? Number(upscaleStartStep) : null,
                noise_amount: selectedFactor ? upscaleNoise : null,
                sharpening: selectedFactor ? Number(sharpening) : null

            };

            await fetch('http://127.0.0.1:8000/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

        } catch (error) {
            console.error("Failed to kick off generation:", error);
            clearInterval(pollInterval);
            setStatus("idle");
        }
    };

    const setResolution = (width, height) => {
        setWidth(width);
        setHeight(height);
    };

    return (
        <div className="sidebar">
            <div className="generation-row">
                <button onClick={handleGenerateClick} className="generate-btn">
                    Generate
                </button>
                <input
                    type="number"
                    className="dark-input clean-input"
                    min="1"
                    value={batch}
                    title="Generations this batch"
                    onChange={(e) => setBatch(Math.max(1, Number(e.target.value)))}
                />
            </div>

            {status !== "idle" && (
                <>
                    <div className="progress-container">
                        <div
                            className="progress-bar-fill"
                            style={{ width: `${progress}%` }}
                        />
                    </div>
                    <div className="status-text">
                        {status === "generating" && `Step Progress: ${progress}%`}
                        {status === "finished" && "Done!"}
                        {status === "generating" && ` | In Queue: ${queueCount}`}
                    </div>
                </>
            )}
            <div className="input-group">
                <label>Prompt</label>
                <textarea
                    className="dark-input"
                    placeholder="A cinematic shot of..."
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                />
            </div>

            <div className="input-group">
                <label>Negative Prompt</label>
                <textarea
                    className="dark-input"
                    placeholder="blurry, low quality..."
                    value={negativePrompt}
                    onChange={(e) => setNegativePrompt(e.target.value)}
                />
            </div>

            <div className="input-group">
                <label>Base Model</label>
                <select
                    className="dark-input"
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                >
                    {models.map((modelName, index) => (
                        <option key={index} value={modelName}>
                            {modelName}
                        </option>
                    ))}
                </select>
            </div>

            <div className="input-group">
                <label>VAE</label>
                <select
                    className="dark-input"
                    value={selectedVae}
                    onChange={(e) => setSelectedVae(e.target.value)}
                >
                    <option value="">Default</option>
                    {vaes.map((vaeName, index) => (
                        <option key={index} value={vaeName}>
                            {vaeName}
                        </option>
                    ))}
                </select>
            </div>

            <div className="input-group">
                <label>Steps: {steps}</label>
                <input
                    type="range"
                    min="1" max="100"
                    value={steps}
                    onChange={(e) => setSteps(Number(e.target.value))}
                />
            </div>

            <div className="input-group">
                <label>Guidance Scale: {guidance}</label>
                <input
                    type="range"
                    min="1" max="15" step="0.5"
                    value={guidance}
                    onChange={(e) => setGuidance(Number(e.target.value))}
                />
            </div>
            <hr />
            <div className="input-group ">
                <div className='input-row'>
                    <input
                        type="checkbox"
                        id="random-seed-check"
                        checked={useRandomSeed}
                        onChange={(e) => setUseRandomSeed(e.target.checked)}
                        style={{ cursor: 'pointer' }}
                    />
                    <label htmlFor="random-seed-check" style={{ cursor: 'pointer', margin: 0, fontSize: '13px' }}>
                        Use Random Seed
                    </label>
                </div>


                {/* Seed Input Field Row */}
                <div className='input-row'>
                    <span style={{ opacity: useRandomSeed ? 0.4 : 1 }}>
                        Manual Seed:
                    </span>
                    <input
                        type="number"
                        className="dark-input clean-input"
                        style={{
                            flexGrow: 1,
                            padding: '6px',
                            margin: 0,
                            opacity: useRandomSeed ? 0.3 : 1,
                            cursor: useRandomSeed ? 'not-allowed' : 'text'
                        }}
                        value={useRandomSeed ? "" : seed}
                        onChange={(e) => setSeed(Number(e.target.value))}
                        disabled={useRandomSeed}
                    />
                </div>
            </div>
            <div className="input-group">
                <label>CLIP skip: {clipSkip}</label>
                <input
                    type="range"
                    min="0" max="5"
                    step="1"
                    value={clipSkip}
                    onChange={(e) => setClipSkip(Number(e.target.value))}
                />
            </div>
            <hr />

            <div className="input-group">
                <label style={{ marginBottom: '12px', display: 'block' }}>Resolution</label>

                {/* Width Row */}
                <div className='input-row'>
                    <span style={{ width: '50px', fontSize: '13px' }}>Width</span>
                    <input
                        type="number"
                        className="dark-input clean-input"
                        min="256" max="2048" step="8"
                        value={width}
                        onChange={(e) => setWidth(Number(e.target.value))}
                    />
                    <input
                        type="range"
                        min="256" max="2048" step="8"
                        value={width}
                        onChange={(e) => setWidth(Number(e.target.value))}
                        style={{ flexGrow: 1, cursor: 'pointer' }}
                    />
                </div>

                {/* Height Row */}
                <div className='input-row'>
                    <span style={{ width: '50px', fontSize: '13px' }}>Height</span>
                    <input
                        type="number"
                        className="dark-input clean-input"
                        min="256" max="2048" step="8"
                        value={height}
                        onChange={(e) => setHeight(Number(e.target.value))}
                    />
                    <input
                        type="range"
                        min="256" max="2048" step="8"
                        value={height}
                        onChange={(e) => setHeight(Number(e.target.value))}
                        style={{ flexGrow: 1, cursor: 'pointer' }}
                    />
                </div>
            </div>
            <div className="input-group">
                <label>Progressive Upscale</label>
                <select
                    className="dark-input"
                    value={selectedFactor}
                    onChange={(e) => setSelectedFactor(e.target.value)}
                >
                    <option value="">None (Base Gen Only)</option>
                    {availableFactors.map((factor, index) => (
                        <option key={index} value={factor}>{factor}x Upscale</option>
                    ))}
                </select>
            </div>

            {selectedFactor && (
                <div>
                    <div className='data-container'>
                        {isCalculating || !upscaleCalc ? (
                            <div style={{ textAlign: 'center', opacity: 0.6 }}>Calculating pipeline schedule...</div>
                        ) : (
                            <div>

                                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                                    <span>Target Resolution:</span>
                                    <strong>{width} × {height}</strong>
                                </div>

                                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                                    <span>Total Upscale Factor:</span>
                                    <strong>{upscaleCalc.total_factor.toFixed(2)}x</strong>
                                </div>

                                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                                    <span>Upscale Cycles:</span>
                                    <strong>{upscaleCalc.upscale_cycles}</strong>
                                </div>

                                {(upscaleCalc.final_resolution[0] > width || upscaleCalc.final_resolution[1] > height) && (
                                    <div className='warning-box'>
                                        <strong>Pipeline Overshoot Warning</strong><br />
                                        Due to the progressive steps, the pipeline will hit a peak resolution of <strong>{upscaleCalc.final_resolution[0]} × {upscaleCalc.final_resolution[1]}</strong> before being downscaled to your target size to preserve quality.
                                        <button onClick={() => setResolution(upscaleCalc.final_resolution[0], upscaleCalc.final_resolution[1])}>Set recommended resolution</button>
                                    </div>
                                )}
                            </div>
                        )}
                    </div>
                    {upscaleSchedule && upscaleSchedule.length > 0 && timestepsData && timestepsData.length > 0 && (
                        <div className='schedule-data-container'>
                            <span>
                                Pipeline Schedule
                            </span>

                            <div style={{
                                display: 'flex',
                                width: '100%',
                                height: '24px',
                                borderRadius: '12px',
                                overflow: 'hidden',
                                backgroundColor: '#0f111a',
                                border: 'none'
                            }}>
                                {(() => {
                                    const totalPipelineSteps = upscaleSchedule.reduce((sum, phase) => sum + phase.steps_to_run, 0);

                                    return upscaleSchedule.map((phase, idx) => {
                                        const widthPercent = (phase.steps_to_run / totalPipelineSteps) * 100;

                                        // Give the base phase a distinct color from the upscale phases
                                        const isBase = phase.phase === "base";
                                        const bgColor = isBase ? '#343B77 ' : (idx % 2 === 0 ? '#9438c5' : '#4f46e5');

                                        return (
                                            <div
                                                key={idx}
                                                style={{
                                                    width: `${widthPercent}%`,
                                                    backgroundColor: bgColor,
                                                    display: 'flex',
                                                    alignItems: 'center',
                                                    justifyContent: 'center',
                                                    fontSize: '10px',
                                                    color: '#ffffff',
                                                    fontWeight: '600',
                                                    borderRight: idx !== upscaleSchedule.length - 1 ? '1px solid #141622' : 'none',
                                                    whiteSpace: 'nowrap',
                                                    overflow: 'hidden',
                                                    textOverflow: 'clip',
                                                    padding: '0 4px',
                                                    transition: 'width 0.3s ease'
                                                }}
                                                title={`${phase.phase}: ${phase.steps_to_run} steps`} // Native tooltip on hover
                                            >
                                                {/* Only show the text if the segment is wide enough (roughly > 10%) */}
                                                {widthPercent > 15 ? `${phase.phase} (${phase.steps_to_run})` : phase.steps_to_run}
                                            </div>
                                        );
                                    });
                                })()}
                            </div>
                            <span>Noise Level Timesteps</span>
                            <div className="chart-wrapper">
                                <ResponsiveContainer width="100%" height="100%">
                                    {/* barCategoryGap adjusts how close the bars are to each other */}
                                    <BarChart data={timestepsData} barCategoryGap="5%">
                                        <defs>
                                            {/* A nice vertical gradient for each individual bar */}
                                            <linearGradient id="colorBar" x1="0" y1="0" x2="0" y2="1">
                                                <stop offset="0%" stopColor="#818cf8" stopOpacity={1} />
                                                <stop offset="100%" stopColor="#4f46e5" stopOpacity={0.7} />
                                            </linearGradient>
                                        </defs>

                                        <XAxis dataKey="step" hide />

                                        {/* Setting the domain ensures the shortest bars don't just disappear to 0 height */}
                                        <YAxis domain={['dataMin - 5', 'dataMax']} hide />

                                        <Tooltip
                                            contentStyle={{ backgroundColor: '#1a1c29', border: '1px solid #3a3f54', borderRadius: '4px', fontSize: '12px', color: '#a4b1cd' }}
                                            itemStyle={{ color: '#e0e0e0', fontWeight: 'bold' }}
                                            labelStyle={{ display: 'none' }}
                                            formatter={(value) => [`Noise: ${value}`, '']}
                                            cursor={{ fill: '#2a2d3d', opacity: 0.5 }} /* Dark highlight block behind the hovered bar */
                                        />

                                        <Bar
                                            dataKey="noiseLevel"
                                            fill="url(#colorBar)"
                                            radius={[2, 2, 0, 0]} /* Rounds the top-left and top-right corners */
                                            isAnimationActive={false}
                                        />
                                    </BarChart>
                                </ResponsiveContainer>
                            </div>
                        </div>

                    )}

                    <div className="input-group">
                        <label>Upscale start step: {upscaleStartStep}</label>
                        <input
                            type="range"
                            min="1" max={steps}
                            value={upscaleStartStep}
                            onChange={(e) => setUpscaleStartStep(Number(e.target.value))}
                        />
                    </div>
                    <div className="input-group">
                        <label>Upscale denoising: {upscaleNoise}</label>
                        <input
                            type="range"
                            min="0.1" max="0.9" step="0.05"
                            value={upscaleNoise}
                            onChange={(e) => setUpscaleNoise(Number(e.target.value))}
                        />
                    </div>
                    <div className="input-group">
                        <label>Sharpening after latent upscale: {sharpening}</label>
                        <input
                            type="range"
                            min="0" max="0.3" step="0.01"
                            value={sharpening}
                            onChange={(e) => setSharpening(Number(e.target.value))}
                        />
                    </div>
                    <div className='input-group'>
                        <div className="input-row">
                            <input
                                type="checkbox"
                                id="save-intermediates"
                                checked={saveIntermediates}
                                onChange={(e) => setSaveIntermediates(e.target.checked)}
                                style={{ cursor: 'pointer' }}
                            />
                            <label htmlFor="save-intermediates" style={{ cursor: 'pointer', margin: 0, fontSize: '13px' }}>
                                Save Intermediate images?
                            </label>
                        </div>
                        <span className='clue'>Saving intermediates uses vae decode for every upscale cycle and will take longer to finish</span>
                    </div>
                </div>
            )}

        </div>

    );
}