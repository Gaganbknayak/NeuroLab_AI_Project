// NeuroLab AI - Interactive Client-side Application

document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initNeuronPlayground();
    initForwardPass();
    initSoftmaxStudio();
    initPlayground();
});

// =========================================================================
// 1. Tab Switching
// =========================================================================
function initTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabPanels = document.querySelectorAll('.tab-panel');

    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetId = btn.getAttribute('data-tab');
            tabButtons.forEach(b => b.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            const targetPanel = document.getElementById(targetId);
            if (targetPanel) targetPanel.classList.add('active');

            // Trigger redraws if needed
            if (targetId === 'tab-forward') {
                runForwardPass();
            } else if (targetId === 'tab-playground' && !window.playgroundTrained) {
                trainPlayground();
            }
        });
    });
}

// =========================================================================
// 2. Single Neuron Simulator
// =========================================================================
function initNeuronPlayground() {
    const s_x1 = document.getElementById('slider-x1');
    const s_w1 = document.getElementById('slider-w1');
    const s_x2 = document.getElementById('slider-x2');
    const s_w2 = document.getElementById('slider-w2');
    const s_x3 = document.getElementById('slider-x3');
    const s_w3 = document.getElementById('slider-w3');
    const s_b  = document.getElementById('slider-b');
    const actSelect = document.getElementById('neuron-activation');

    const inputs = [s_x1, s_w1, s_x2, s_w2, s_x3, s_w3, s_b, actSelect];

    inputs.forEach(input => {
        input.addEventListener('input', updateNeuronSimulation);
    });

    // Presets
    document.getElementById('btn-preset-concert').addEventListener('click', () => {
        s_x1.value = 1.0; s_w1.value = 4.5;
        s_x2.value = 1.0; s_w2.value = -2.5;
        s_x3.value = 1.0; s_w3.value = 3.5;
        s_b.value = -2.0;
        actSelect.value = 'sigmoid';
        updateNeuronSimulation();
    });

    document.getElementById('btn-preset-and').addEventListener('click', () => {
        s_x1.value = 1.0; s_w1.value = 3.0;
        s_x2.value = 1.0; s_w2.value = 3.0;
        s_x3.value = 0.0; s_w3.value = 0.0;
        s_b.value = -4.5;
        actSelect.value = 'sigmoid';
        updateNeuronSimulation();
    });

    document.getElementById('btn-preset-or').addEventListener('click', () => {
        s_x1.value = 1.0; s_w1.value = 3.0;
        s_x2.value = 0.0; s_w2.value = 3.0;
        s_x3.value = 0.0; s_w3.value = 0.0;
        s_b.value = -1.5;
        actSelect.value = 'sigmoid';
        updateNeuronSimulation();
    });

    document.getElementById('btn-preset-zero').addEventListener('click', () => {
        s_x1.value = 0.0; s_w1.value = 1.0;
        s_x2.value = 0.0; s_w2.value = 1.0;
        s_x3.value = 0.0; s_w3.value = 1.0;
        s_b.value = 0.0;
        actSelect.value = 'relu';
        updateNeuronSimulation();
    });

    updateNeuronSimulation();
}

async function updateNeuronSimulation() {
    const x1 = parseFloat(document.getElementById('slider-x1').value);
    const w1 = parseFloat(document.getElementById('slider-w1').value);
    const x2 = parseFloat(document.getElementById('slider-x2').value);
    const w2 = parseFloat(document.getElementById('slider-w2').value);
    const x3 = parseFloat(document.getElementById('slider-x3').value);
    const w3 = parseFloat(document.getElementById('slider-w3').value);
    const b  = parseFloat(document.getElementById('slider-b').value);
    const act = document.getElementById('neuron-activation').value;

    // Update labels
    document.getElementById('val-x1').textContent = x1.toFixed(1);
    document.getElementById('val-w1').textContent = (w1 >= 0 ? '+' : '') + w1.toFixed(1);
    document.getElementById('val-x2').textContent = x2.toFixed(1);
    document.getElementById('val-w2').textContent = (w2 >= 0 ? '+' : '') + w2.toFixed(1);
    document.getElementById('val-x3').textContent = x3.toFixed(1);
    document.getElementById('val-w3').textContent = (w3 >= 0 ? '+' : '') + w3.toFixed(1);
    document.getElementById('val-b').textContent = (b >= 0 ? '+' : '') + b.toFixed(1);

    // Update SVG elements
    document.getElementById('svg-x1').textContent = x1.toFixed(1);
    document.getElementById('svg-w1').textContent = `w₁: ${w1 >= 0 ? '+' : ''}${w1.toFixed(1)}`;
    document.getElementById('svg-x2').textContent = x2.toFixed(1);
    document.getElementById('svg-w2').textContent = `w₂: ${w2 >= 0 ? '+' : ''}${w2.toFixed(1)}`;
    document.getElementById('svg-x3').textContent = x3.toFixed(1);
    document.getElementById('svg-w3').textContent = `w₃: ${w3 >= 0 ? '+' : ''}${w3.toFixed(1)}`;
    document.getElementById('svg-b').textContent = `${b >= 0 ? '+' : ''}${b.toFixed(1)}`;
    document.getElementById('svg-act-short').textContent = act.toUpperCase();

    // Style connection lines based on weights
    styleSynapseLine('line-x1', w1);
    styleSynapseLine('line-x2', w2);
    styleSynapseLine('line-x3', w3);

    try {
        const response = await fetch('/api/neuron/simulate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                inputs: [x1, x2, x3],
                weights: [w1, w2, w3],
                bias: b,
                activation: act
            })
        });

        const res = await response.json();
        if (res.success) {
            const data = res.data;
            document.getElementById('svg-z').textContent = `z = ${data.z_score.toFixed(2)}`;
            document.getElementById('svg-a').textContent = data.activated_output.toFixed(2);
            document.getElementById('math-sum-line').textContent = data.formula_z;
            document.getElementById('math-act-line').textContent = data.formula_a;
            document.getElementById('math-slope-line').textContent = `Local Slope ${data.gradient_formula}`;

            // Firing indicator
            const banner = document.getElementById('neuron-status-banner');
            const dot = document.getElementById('neuron-status-dot');
            const statusText = document.getElementById('neuron-status-text');

            if (data.is_firing) {
                banner.className = 'status-banner';
                dot.className = 'status-indicator active';
                statusText.textContent = `⚡ Firing Action Potential! (a = ${data.activated_output.toFixed(3)})`;
            } else {
                banner.className = 'status-banner inactive';
                dot.className = 'status-indicator inactive';
                statusText.textContent = `💤 Inhibited / Sub-Threshold (a = ${data.activated_output.toFixed(3)})`;
            }
        }
    } catch (err) {
        console.error("Neuron simulation error:", err);
    }
}

function styleSynapseLine(lineId, weight) {
    const line = document.getElementById(lineId);
    if (!line) return;
    const absW = Math.abs(weight);
    line.setAttribute('stroke-width', Math.max(1.5, Math.min(8, absW * 1.5)));
    line.setAttribute('stroke', weight >= 0 ? '#38a169' : '#e53e3e');
}

// =========================================================================
// 3. Multi-Layer Forward Pass Visualizer
// =========================================================================
function initForwardPass() {
    document.getElementById('btn-run-forward').addEventListener('click', runForwardPass);
    document.getElementById('forward-arch').addEventListener('change', () => {
        const arch = document.getElementById('forward-arch').value;
        if (arch === '3,4,1') document.getElementById('forward-input-vec').value = '1.5, 0.8, -0.5';
        else if (arch === '2,4,2') document.getElementById('forward-input-vec').value = '2.0, -1.2';
        else if (arch === '4,6,3') document.getElementById('forward-input-vec').value = '1.0, 2.5, -0.5, 0.2';
        runForwardPass();
    });
}

async function runForwardPass() {
    const archStr = document.getElementById('forward-arch').value;
    const arch = archStr.split(',').map(Number);
    const hiddenAct = document.getElementById('forward-hidden-act').value;
    const outputAct = document.getElementById('forward-output-act').value;
    const inputVecStr = document.getElementById('forward-input-vec').value;
    const inputVec = inputVecStr.split(',').map(Number);

    if (inputVec.length !== arch[0]) {
        alert(`Input vector length (${inputVec.length}) must match Input Layer size (${arch[0]})!`);
        return;
    }

    try {
        const res = await fetch('/api/network/forward', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                architecture: arch,
                hidden_activation: hiddenAct,
                output_activation: outputAct,
                input_vector: inputVec
            })
        });

        const data = await res.json();
        if (data.success) {
            renderNetworkGraph(arch, data.data);
            renderForwardTraceTable(data.data);
        }
    } catch (e) {
        console.error("Forward pass error:", e);
    }
}

function renderNetworkGraph(arch, trace) {
    const svg = document.getElementById('network-svg');
    svg.innerHTML = '';

    const width = 850;
    const height = 360;
    const numLayers = arch.length;
    const xStep = width / (numLayers + 1);

    const layerPositions = [];

    // Calculate node coordinates
    for (let l = 0; l < numLayers; l++) {
        const count = arch[l];
        const x = xStep * (l + 1);
        const yStep = height / (count + 1);
        const positions = [];
        for (let i = 0; i < count; i++) {
            positions.push({ x, y: yStep * (i + 1) });
        }
        layerPositions.push(positions);
    }

    // Draw Synaptic Connections (Weights)
    for (let l = 0; l < numLayers - 1; l++) {
        const currentLayer = layerPositions[l];
        const nextLayer = layerPositions[l + 1];
        const transition = trace.transitions[l];

        for (let i = 0; i < currentLayer.length; i++) {
            for (let j = 0; j < nextLayer.length; j++) {
                const w = transition.weights[i][j];
                const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
                line.setAttribute('x1', currentLayer[i].x);
                line.setAttribute('y1', currentLayer[i].y);
                line.setAttribute('x2', nextLayer[j].x);
                line.setAttribute('y2', nextLayer[j].y);
                line.setAttribute('stroke', w >= 0 ? 'rgba(56, 161, 105, 0.45)' : 'rgba(229, 62, 62, 0.45)');
                line.setAttribute('stroke-width', Math.max(1, Math.min(4, Math.abs(w) * 2)));
                svg.appendChild(line);
            }
        }
    }

    // Layer Labels at top
    const layerNames = ['Input Layer', ...trace.transitions.map(t => `${t.layer_name} (${t.activation_function})`)];
    for (let l = 0; l < numLayers; l++) {
        const x = xStep * (l + 1);
        const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
        text.setAttribute('x', x);
        text.setAttribute('y', 25);
        text.setAttribute('text-anchor', 'middle');
        text.setAttribute('fill', '#94a3b8');
        text.setAttribute('font-size', '12');
        text.setAttribute('font-weight', 'bold');
        text.textContent = layerNames[l];
        svg.appendChild(text);
    }

    // Draw Nodes
    // Input Nodes
    for (let i = 0; i < layerPositions[0].length; i++) {
        const pos = layerPositions[0][i];
        const val = trace.input_layer.values[i];
        drawNode(svg, pos.x, pos.y, `x${i+1}`, val.toFixed(2), '#3b82f6');
    }

    // Hidden & Output Nodes
    for (let l = 1; l < numLayers; l++) {
        const transition = trace.transitions[l - 1];
        const isOutput = (l === numLayers - 1);
        const color = isOutput ? '#10b981' : '#8b5cf6';

        for (let j = 0; j < layerPositions[l].length; j++) {
            const pos = layerPositions[l][j];
            const a = transition.activations_a[j];
            const label = isOutput ? `ŷ${j+1}` : `h${j+1}`;
            drawNode(svg, pos.x, pos.y, label, a.toFixed(2), color);
        }
    }
}

function drawNode(svg, cx, cy, label, value, color) {
    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");

    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute('cx', cx);
    circle.setAttribute('cy', cy);
    circle.setAttribute('r', 22);
    circle.setAttribute('fill', '#1e293b');
    circle.setAttribute('stroke', color);
    circle.setAttribute('stroke-width', '2.5');
    group.appendChild(circle);

    const txtLabel = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txtLabel.setAttribute('x', cx);
    txtLabel.setAttribute('y', cy - 4);
    txtLabel.setAttribute('text-anchor', 'middle');
    txtLabel.setAttribute('fill', '#94a3b8');
    txtLabel.setAttribute('font-size', '10');
    txtLabel.textContent = label;
    group.appendChild(txtLabel);

    const txtVal = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txtVal.setAttribute('x', cx);
    txtVal.setAttribute('y', cy + 10);
    txtVal.setAttribute('text-anchor', 'middle');
    txtVal.setAttribute('fill', '#ffffff');
    txtVal.setAttribute('font-weight', 'bold');
    txtVal.setAttribute('font-size', '11');
    txtVal.textContent = value;
    group.appendChild(txtVal);

    svg.appendChild(group);
}

function renderForwardTraceTable(trace) {
    const container = document.getElementById('forward-trace-output');
    let html = '';

    trace.transitions.forEach(tr => {
        html += `
        <div class="trace-layer-card">
            <div class="trace-layer-title">⚡ ${tr.layer_name.toUpperCase()} (Activation: ${tr.activation_function.toUpperCase()})</div>
            <div class="neuron-chips-grid">
        `;
        tr.neurons.forEach(n => {
            html += `
                <div class="neuron-chip">
                    <b>${n.neuron_id}:</b> z = <span class="val">${n.z.toFixed(3)}</span> → a = <span class="val" style="color:#10b981">${n.a.toFixed(3)}</span>
                </div>
            `;
        });
        html += `
            </div>
        </div>
        `;
    });

    html += `
        <div class="trace-layer-card" style="border-color:#10b981;">
            <div class="trace-layer-title" style="color:#10b981">🎯 Final Output Prediction:</div>
            <div style="font-size:1.1rem; font-weight:bold; color:#f8fafc">
                ${trace.final_output.map((v, i) => `Output ${i+1}: ${v.toFixed(4)} (${(v*100).toFixed(2)}%)`).join(' | ')}
            </div>
        </div>
    `;

    container.innerHTML = html;
}

// =========================================================================
// 4. Softmax Studio
// =========================================================================
function initSoftmaxStudio() {
    const logitIds = ['logit-0', 'logit-1', 'logit-2', 'logit-3'];
    logitIds.forEach(id => {
        document.getElementById(id).addEventListener('input', updateSoftmax);
    });

    const tempSlider = document.getElementById('slider-temp');
    tempSlider.addEventListener('input', () => {
        document.getElementById('val-temp').textContent = parseFloat(tempSlider.value).toFixed(1);
        updateSoftmax();
    });

    updateSoftmax();
}

async function updateSoftmax() {
    const logits = [
        parseFloat(document.getElementById('logit-0').value) || 0,
        parseFloat(document.getElementById('logit-1').value) || 0,
        parseFloat(document.getElementById('logit-2').value) || 0,
        parseFloat(document.getElementById('logit-3').value) || 0
    ];
    const temp = parseFloat(document.getElementById('slider-temp').value) || 1.0;
    const labels = ["Cat 🐱", "Dog 🐶", "Bird 🐦", "Fox 🦊"];

    try {
        const res = await fetch('/api/softmax/compute', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                logits: logits,
                temperature: temp,
                labels: labels
            })
        });

        const data = await res.json();
        if (data.success) {
            const container = document.getElementById('softmax-bars-container');
            container.innerHTML = '';

            data.results.forEach(r => {
                const isWinner = r.label === data.winning_class;
                const item = document.createElement('div');
                item.className = 'softmax-bar-item';
                if (isWinner) item.style.borderColor = '#10b981';

                item.innerHTML = `
                    <div class="bar-meta">
                        <span>${r.label} (Logit: ${r.logit.toFixed(1)}) ${isWinner ? '👑 Winning Class' : ''}</span>
                        <span style="color:${isWinner ? '#10b981' : '#38bdf8'}">${r.percentage.toFixed(1)}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: ${r.percentage}%; background:${isWinner ? 'linear-gradient(90deg, #10b981, #34d399)' : 'linear-gradient(90deg, #3b82f6, #60a5fa)'}"></div>
                    </div>
                `;
                container.appendChild(item);
            });

            document.getElementById('softmax-total').textContent = `Total Sum: ${(data.total_probability * 100).toFixed(1)}% (Guaranteed 1.0000)`;
        }
    } catch (e) {
        console.error("Softmax error:", e);
    }
}

// =========================================================================
// 5. Non-Linear Playground
// =========================================================================
function initPlayground() {
    document.getElementById('slider-play-neurons').addEventListener('input', (e) => {
        document.getElementById('val-play-neurons').textContent = e.target.value;
    });

    document.getElementById('slider-play-layers').addEventListener('input', (e) => {
        document.getElementById('val-play-layers').textContent = e.target.value;
    });

    document.getElementById('slider-play-noise').addEventListener('input', (e) => {
        document.getElementById('val-play-noise').textContent = parseFloat(e.target.value).toFixed(2);
    });

    document.getElementById('btn-train-play').addEventListener('click', trainPlayground);
}

async function trainPlayground() {
    window.playgroundTrained = true;
    const dataset = document.getElementById('play-dataset').value;
    const activation = document.getElementById('play-activation').value;
    const neurons = parseInt(document.getElementById('slider-play-neurons').value);
    const layers = parseInt(document.getElementById('slider-play-layers').value);
    const noise = parseFloat(document.getElementById('slider-play-noise').value);

    const spinner = document.getElementById('play-spinner');
    const img = document.getElementById('boundary-img');
    const metrics = document.getElementById('play-metrics');

    spinner.style.display = 'block';
    img.style.display = 'none';

    try {
        const res = await fetch('/api/playground/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset: dataset,
                activation: activation,
                hidden_neurons: neurons,
                num_layers: layers,
                noise: noise,
                max_iter: 400
            })
        });

        const data = await res.json();
        spinner.style.display = 'none';

        if (data.success) {
            img.src = data.boundary_image;
            img.style.display = 'block';

            metrics.style.display = 'grid';
            document.getElementById('metric-test-acc').textContent = `${data.test_accuracy.toFixed(1)}%`;
            document.getElementById('metric-train-acc').textContent = `${data.train_accuracy.toFixed(1)}%`;
            document.getElementById('metric-epochs').textContent = data.epochs_completed;
            document.getElementById('metric-loss').textContent = data.final_loss.toFixed(4);
        }
    } catch (e) {
        spinner.style.display = 'none';
        console.error("Playground error:", e);
    }
}
