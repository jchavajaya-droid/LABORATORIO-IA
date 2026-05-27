// ==========================================
// 1. DATASET DE ENTRENAMIENTO (JSON Nativo)
// ==========================================
const dataset = [
    // Positivos (Clase 1)
    { text: "El servidor Proxmox es muy estable", label: 1 },
    { text: "El despliegue de la API en Docker fue un exito total", label: 1 },
    { text: "Hexagonal architecture simplifica las pruebas unitarias", label: 1 },
    { text: "El pipeline de CI/CD redujo los errores en produccion", label: 1 },
    { text: "Me encanta como gestiona la memoria este cluster de Kubernetes", label: 1 },
    
    // Negativos (Clase 0)
    { text: "El despliegue en Docker fallo por memoria", label: 0 },
    { text: "La base de datos PostgreSQL sufrio un deadlock fatal", label: 0 },
    { text: "El switch de Cisco perdio las tablas de ruteo OSPF", label: 0 },
    { text: "Mucha latencia y perdida de paquetes en el segmento de red", label: 0 },
    { text: "El codigo monolítico es un espagueti imposible de mantener", label: 0 }
];

// Hiperparámetros iniciales (Reto Académico: Modificables en código)
const HYPERPARAMS = {
    learningRate: 5.0,
    epochs: 3
};

// ==========================================
// 2. PROCESAMIENTO DE NLP (Tokenización Simple)
// ==========================================
// Creamos un vocabulario único basado en palabras del dataset
let vocabulary = [];
function buildVocabulary(data) {
    let allWords = [];
    data.forEach(item => {
        const cleanText = item.text.toLowerCase().replace(/[^a-z0-9áéíóúñ ]/g, "");
        allWords.push(...cleanText.split(" "));
    });
    vocabulary = [...new Set(allWords)]; // Remover duplicados
}

// Convertimos texto plano a un Vector Binario (Bag of Words)
function textToVector(text) {
    const vector = new Array(vocabulary.length).fill(0);
    const cleanText = text.toLowerCase().replace(/[^a-z0-9áéíóúñ ]/g, "").split(" ");
    cleanText.forEach(word => {
        const index = vocabulary.indexOf(word);
        if (index !== -1) {
            vector[index] = 1; 
        }
    });
    return vector;
}

// ==========================================
// 3. ARQUITECTURA DE LA RED NEURONAL (Gentle-ai Mockup Conceptual)
// ==========================================
class NeuralNetwork {
    constructor(inputSize, learningRate) {
        this.weights = new Array(inputSize).fill(0).map(() => Math.random() * 2 - 1);
        this.bias = Math.random() * 2 - 1;
        this.lr = learningRate;
    }

    // Función de activación Sigmoide (Para salida entre 0 y 1)
    sigmoid(z) {
        return 1 / (1 + Math.exp(-z));
    }

    // Inferencia (Forward Pass)
    predict(inputVector) {
        let sum = this.bias;
        for (let i = 0; i < inputVector.length; i++) {
            sum += inputVector[i] * this.weights[i];
        }
        return this.sigmoid(sum);
    }

    // Entrenamiento (Backpropagation Simplificado)
    train(datasetVectors, epochs, onEpochEnd) {
        let currentEpoch = 0;
        
        const interval = setInterval(() => {
            let totalLoss = 0;
            let correctPredictions = 0;

            datasetVectors.forEach(item => {
                const output = this.predict(item.vector);
                const error = item.label - output;
                totalLoss += Math.pow(error, 2);

                // Calcular precisión binaria
                const predictionClass = output >= 0.5 ? 1 : 0;
                if (predictionClass === item.label) correctPredictions++;

                // Ajustar pesos y bias (Gradiente descendente)
                for (let i = 0; i < this.weights.length; i++) {
                    this.weights[i] += this.lr * error * item.vector[i];
                }
                this.bias += this.lr * error;
            });

            const currentAccuracy = (correctPredictions / datasetVectors.length) * 100;
            currentEpoch++;
            
            onEpochEnd(currentEpoch, currentAccuracy, totalLoss / datasetVectors.length);

            if (currentEpoch >= epochs) {
                clearInterval(interval);
                onTrainingComplete();
            }
        }, 30); // Animación rápida en UI
    }
}

// ==========================================
// 4. CONTROLADORES DE INTERFAZ DE USUARIO (UI)
// ==========================================
const logTerminal = document.getElementById("log-terminal");
const statusCore = document.getElementById("status-core");
const accuracyVal = document.getElementById("accuracy-val");
const accuracyBar = document.getElementById("accuracy-bar");
const payloadInput = document.getElementById("payload-input");
const btnAnalyze = document.getElementById("btn-analyze");
const wordCountText = document.getElementById("word-count");
const sentimentResult = document.getElementById("sentiment-result");
const confidencePercentage = document.getElementById("confidence-percentage");
const gaugeContainer = document.getElementById("gauge-container");

function addLog(message) {
    const time = new Date().toLocaleTimeString();
    logTerminal.innerHTML += `<div>[${time}] ${message}</div>`;
    logTerminal.scrollTop = logTerminal.scrollHeight;
}

// Inicializar bloques del medidor visual (captura)
function renderGauge(percentage, isUncertain = false) {
    gaugeContainer.innerHTML = "";
    const totalBlocks = 20;
    const activeBlocks = Math.round((percentage / 100) * totalBlocks);
    
    for (let i = 0; i < totalBlocks; i++) {
        const block = document.createElement("div");
        block.className = `w-1.5 h-4 rounded-sm transition-all duration-300 ${
            i < activeBlocks 
                ? (isUncertain ? "bg-amber-500" : "bg-blue-500") 
                : "bg-slate-800"
        }`;
        gaugeContainer.appendChild(block);
    }
}

// ==========================================
// 5. FLUJO DE EJECUCIÓN PRINCIPAL
// ==========================================
buildVocabulary(dataset);
addLog(`Vocabulario estructurado: ${vocabulary.length} dimensiones únicas.`);

const preparedData = dataset.map(item => ({
    vector: textToVector(item.text),
    label: item.label
}));

addLog("Iniciando entrenamiento del núcleo de la red...");
const brain = new NeuralNetwork(vocabulary.length, HYPERPARAMS.learningRate);

// Disparar entrenamiento paso a paso
brain.train(preparedData, HYPERPARAMS.epochs, (epoch, accuracy, loss) => {
    statusCore.innerText = `EPOCH ${epoch}/${HYPERPARAMS.epochs}`;
    accuracyVal.innerText = `${accuracy.toFixed(1)}%`;
    accuracyBar.style.width = `${accuracy}%`;
    
    if (epoch % 10 === 0 || epoch === 1) {
        addLog(`Época ${epoch} -> Pérdida (Loss): ${loss.toFixed(4)} | Precisión: ${accuracy.toFixed(1)}%`);
    }
});

function onTrainingComplete() {
    statusCore.innerText = "READY";
    statusCore.className = "text-emerald-400 font-bold";
    addLog("✓ Red Neuronal entrenada exitosamente.");
    
    // Habilitar interfaz para el estudiante
    payloadInput.removeAttribute("disabled");
    btnAnalyze.removeAttribute("disabled");
    payloadInput.placeholder = "Enter the product review or text fragment here for deep sentiment analysis...";
}

// Escuchar cambios en la escritura
payloadInput.addEventListener("input", (e) => {
    const words = e.target.value.trim().split(/\s+/).filter(w => w.length > 0);
    wordCountText.innerText = String(words.length).padStart(3, '0');
});

// Evento de Inferencia al clickear el botón
btnAnalyze.addEventListener("click", () => {
    const textToTest = payloadInput.value.trim();
    if (!textToTest) return;

    addLog(`Ejecutando inferencia para payload activo...`);
    const vector = textToVector(textToTest);
    const score = brain.predict(vector); // Retorna un valor continuo entre 0.0 y 1.0

    // Conversión a porcentaje y evaluación de Incertidumbre
    let confidence = 0;
    let sentimentStr = "";
    let iconStr = "🤖";
    let isUncertain = false;

    // Distancia al umbral de incertidumbre (Concepto 6.4)
    // Un score cercano a 0.5 significa que la red no tiene idea clara de qué es.
    if (score > 0.45 && score < 0.55) {
        isUncertain = true;
        confidence = Math.round((1 - Math.abs(score - 0.5) * 2) * 100); 
        sentimentStr = "Incertidumbre Extrema";
        iconStr = "⚠️";
        sentimentResult.className = "text-xl font-bold text-amber-500";
    } else if (score >= 0.5) {
        confidence = Math.round(score * 100);
        sentimentStr = "Positivo";
        iconStr = "😊";
        sentimentResult.className = "text-xl font-bold text-emerald-400";
    } else {
        confidence = Math.round((1 - score) * 100);
        sentimentStr = "Negativo";
        iconStr = "😡";
        sentimentResult.className = "text-xl font-bold text-rose-500";
    }

    // Actualizar UI con resultados
    sentimentResult.innerText = isUncertain ? sentimentStr : `${confidence}% ${sentimentStr}`;
    document.getElementById("sentiment-icon").innerText = iconStr;
    confidencePercentage.innerText = `${confidence}%`;
    
    renderGauge(confidence, isUncertain);
    addLog(`Predicción finalizada. Score crudo: ${score.toFixed(4)}.`);
});

// Inicializar indicador vacío
renderGauge(0);