// ======================================================
// VeriSight AI - Complete Frontend Controller
// ======================================================

"use strict";

// ======================================================
// 1. HTML ELEMENTS
// ======================================================

const videoInput = document.getElementById("videoInput");
const uploadArea = document.getElementById("uploadArea");
const previewContainer = document.getElementById("previewContainer");
const videoPreview = document.getElementById("videoPreview");
const fileName = document.getElementById("fileName");
const removeVideo = document.getElementById("removeVideo");

const uploadForm = document.getElementById("uploadForm");
const analyzeButton = document.getElementById("analyzeButton");
const message = document.getElementById("message");

const uploadTab = document.getElementById("uploadTab");
const urlTab = document.getElementById("urlTab");

const uploadPanel = document.getElementById("uploadPanel");
const urlPanel = document.getElementById("urlPanel");

const videoUrl = document.getElementById("videoUrl");
const sourceType = document.getElementById("sourceType");

const result = document.getElementById("result");
const resultStatus = document.getElementById("resultStatus");

const predictionBadge = document.getElementById("predictionBadge");
const predictionDescription = document.getElementById("predictionDescription");

const confidenceValue = document.getElementById("confidenceValue");
const confidenceBar = document.getElementById("confidenceBar");

const statusValue = document.getElementById("statusValue");
const modelNameValue = document.getElementById("modelNameValue");
const framesValue = document.getElementById("framesValue");
const framesScoredValue = document.getElementById("framesScoredValue");

const videoIdValue = document.getElementById("videoIdValue");
const resultFilename = document.getElementById("resultFilename");
const resultSource = document.getElementById("resultSource");
const statusValueDetails = document.getElementById("statusValueDetails");

const resultNote = document.getElementById("resultNote");

const analyzeAnother = document.getElementById("analyzeAnother");


// ======================================================
// 2. CONFIGURATION
// ======================================================

const CONFIG = {

    uploadEndpoint: "/upload",

    maxFileSize: 100 * 1024 * 1024,

    allowedExtensions: [
        "mp4",
        "avi",
        "mov",
        "mkv",
        "webm"
    ]

};


// ======================================================
// 3. APPLICATION STATE
// ======================================================

let selectedFile = null;

let currentSource = "Upload";

let isAnalyzing = false;


// ======================================================
// 4. MESSAGE HANDLER
// ======================================================

function showMessage(text, type = "info") {

    if (!message) return;

    message.textContent = text;

    message.dataset.type = type;

}


function clearMessage() {

    if (!message) return;

    message.textContent = "";

    message.removeAttribute("data-type");

}


// ======================================================
// 5. BUTTON LOADING STATE
// ======================================================

function setLoading(loading) {

    isAnalyzing = loading;

    analyzeButton.disabled = loading;

    if (loading) {

        analyzeButton.textContent = "Analyzing Video...";

    } else {

        analyzeButton.textContent = "Analyze Video";

    }

}


// ======================================================
// 6. FILE VALIDATION
// ======================================================

function validateFile(file) {

    if (!file) {

        return "Please select a video.";

    }

    const extension = file.name
        .split(".")
        .pop()
        .toLowerCase();

    if (!CONFIG.allowedExtensions.includes(extension)) {

        return "Unsupported video format.";

    }

    if (file.size > CONFIG.maxFileSize) {

        return "Video size must not exceed 100 MB.";

    }

    if (file.size === 0) {

        return "Selected video is empty.";

    }

    return null;

}


// ======================================================
// 7. UPDATE ANALYZE BUTTON
// ======================================================

function updateAnalyzeButton() {

    if (isAnalyzing) return;

    if (currentSource === "Upload") {

        analyzeButton.disabled = !selectedFile;

    } else {

        analyzeButton.disabled = !videoUrl.value.trim();

    }

}


// ======================================================
// 8. VIDEO PREVIEW
// ======================================================

function displayVideoPreview(file) {

    const validationError = validateFile(file);

    if (validationError) {

        showMessage(validationError, "error");

        return;

    }

    selectedFile = file;

    const videoURL = URL.createObjectURL(file);

    videoPreview.src = videoURL;

    fileName.textContent = file.name;

    previewContainer.hidden = false;

    uploadArea.hidden = true;

    clearMessage();

    updateAnalyzeButton();

}


// ======================================================
// 9. FILE SELECTION
// ======================================================

videoInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) return;

    displayVideoPreview(file);

});


// ======================================================
// 10. REMOVE VIDEO
// ======================================================

function clearSelectedVideo() {

    if (videoPreview.src.startsWith("blob:")) {

        URL.revokeObjectURL(videoPreview.src);

    }

    videoPreview.pause();

    videoPreview.removeAttribute("src");

    videoPreview.load();

    videoInput.value = "";

    selectedFile = null;

    previewContainer.hidden = true;

    uploadArea.hidden = false;

    updateAnalyzeButton();

}


removeVideo.addEventListener("click", function () {

    clearSelectedVideo();

    clearMessage();

});


// ======================================================
// 11. DRAG AND DROP SUPPORT
// ======================================================

uploadArea.addEventListener("dragover", function (event) {

    event.preventDefault();

    uploadArea.classList.add("drag-over");

});


uploadArea.addEventListener("dragleave", function () {

    uploadArea.classList.remove("drag-over");

});


uploadArea.addEventListener("drop", function (event) {

    event.preventDefault();

    uploadArea.classList.remove("drag-over");

    if (currentSource !== "Upload") return;

    const file = event.dataTransfer.files[0];

    if (!file) return;

    try {

        const transfer = new DataTransfer();

        transfer.items.add(file);

        videoInput.files = transfer.files;

    } catch (error) {

        console.warn("File input assignment unavailable:", error);

    }

    displayVideoPreview(file);

});


// ======================================================
// 12. TAB SWITCHING
// ======================================================

function switchTab(tab) {

    clearMessage();

    if (tab === "upload") {

        currentSource = "Upload";

        sourceType.value = "Upload";

        uploadTab.classList.add("active");

        urlTab.classList.remove("active");

        uploadTab.setAttribute("aria-selected", "true");

        urlTab.setAttribute("aria-selected", "false");

        uploadPanel.hidden = false;

        urlPanel.hidden = true;

    }

    else {

        currentSource = "URL";

        uploadTab.classList.remove("active");

        urlTab.classList.add("active");

        uploadTab.setAttribute("aria-selected", "false");

        urlTab.setAttribute("aria-selected", "true");

        uploadPanel.hidden = true;

        urlPanel.hidden = false;

    }

    updateAnalyzeButton();

}


uploadTab.addEventListener("click", function () {

    switchTab("upload");

});


urlTab.addEventListener("click", function () {

    switchTab("url");

});


// ======================================================
// 13. URL SOURCE DETECTION
// ======================================================

function detectVideoSource(url) {

    try {

        const parsedURL = new URL(url);

        const hostname = parsedURL.hostname
            .toLowerCase()
            .replace(/^www\./, "");

        if (
            hostname === "youtube.com" ||
            hostname === "m.youtube.com" ||
            hostname === "youtu.be" ||
            hostname === "youtube-nocookie.com"
        ) {

            return "YouTube";

        }

        if (
            hostname === "instagram.com" ||
            hostname === "instagr.am"
        ) {

            return "Instagram";

        }

        return null;

    } catch (error) {

        return null;

    }

}


// ======================================================
// 14. URL INPUT VALIDATION
// ======================================================

videoUrl.addEventListener("input", function () {

    updateAnalyzeButton();

    clearMessage();

});


// ======================================================
// 15. RESET RESULT CARD
// ======================================================

function resetResult() {

    result.hidden = true;

    resultStatus.textContent = "Analysis Complete";

    predictionBadge.textContent = "--";

    predictionBadge.className = "prediction-badge";

    predictionDescription.textContent =
        "Video analysis result will appear here.";

    confidenceValue.textContent = "0%";

    confidenceBar.style.width = "0%";

    statusValue.textContent = "Waiting";

    if (modelNameValue) {
        modelNameValue.textContent = "EfficientNet-B0";
    }

    framesValue.textContent = "--";

    if (framesScoredValue) {
        framesScoredValue.textContent = "1 middle frame";
    }

    videoIdValue.textContent = "--";

    resultFilename.textContent = "--";

    resultSource.textContent = "--";

    statusValueDetails.textContent = "--";

    resultNote.textContent =
        "Deepfake detection results may vary depending on video quality and model performance.";

}


// ======================================================
// 16. CONFIDENCE SCORE HANDLER
// ======================================================

function updateConfidence(confidence) {

    if (
        confidence === null ||
        confidence === undefined ||
        confidence === ""
    ) {

        confidenceValue.textContent = "N/A";

        confidenceBar.style.width = "0%";

        return;

    }

    let value = Number(confidence);

    if (!Number.isFinite(value)) {

        confidenceValue.textContent = "N/A";

        confidenceBar.style.width = "0%";

        return;

    }

    // Convert decimal confidence to percentage.

    if (value >= 0 && value <= 1) {

        value = value * 100;

    }

    value = Math.max(0, Math.min(100, value));

    confidenceValue.textContent =
        value.toFixed(2) + "%";

    confidenceBar.style.width =
        value + "%";

}


// ======================================================
// 17. DISPLAY ANALYSIS RESULT
// ======================================================

function displayResult(data) {

    resetResult();

    const prediction = data.prediction;

    const status = data.status || "Completed";

    const normalizedPrediction = prediction
        ? String(prediction).trim().toLowerCase()
        : "";

    resultStatus.textContent = status;

    statusValue.textContent = status;

    statusValueDetails.textContent = status;

    // ----------------------------------------------
    // PREDICTION
    // ----------------------------------------------

    if (
        normalizedPrediction === "real" ||
        normalizedPrediction === "authentic"
    ) {

        predictionBadge.textContent = "REAL";

        predictionBadge.classList.add("real");

        predictionDescription.textContent =
            "The model classified this video as Real.";

    }

    else if (
        normalizedPrediction === "fake" ||
        normalizedPrediction === "deepfake"
    ) {

        predictionBadge.textContent = "FAKE";

        predictionBadge.classList.add("fake");

        predictionDescription.textContent =
            "The model classified this video as Fake.";

    }

    else {

        predictionBadge.textContent = "PENDING";

        predictionDescription.textContent =
            data.message ||
            "Video processing completed. Model classification is not available yet.";

    }


    // ----------------------------------------------
    // CONFIDENCE
    // ----------------------------------------------

    updateConfidence(data.confidence);


    // ----------------------------------------------
    // VIDEO DETAILS
    // ----------------------------------------------

    videoIdValue.textContent =
        data.video_id ?? "--";

    resultFilename.textContent =
        data.filename || "--";

    resultSource.textContent =
        data.source_type || currentSource;

    if (modelNameValue && data.model_name) {
        modelNameValue.textContent = data.model_name;
    }

    framesValue.textContent =
        data.frames_extracted ?? "--";

    if (framesScoredValue) {
        const framesScored = Number(data.frames_scored);

        if (Number.isInteger(framesScored) && framesScored >= 0) {
            framesScoredValue.textContent = framesScored === 1
                ? "1 middle frame"
                : framesScored + " middle frames";
        }
    }


    // ----------------------------------------------
    // RESULT NOTE
    // ----------------------------------------------

    if (data.note) {

        resultNote.textContent = data.note;

    }

    else {

        resultNote.textContent =
            "This is an experimental AI detection system. Results should not be considered definitive proof of authenticity.";

    }


    // ----------------------------------------------
    // SHOW RESULT
    // ----------------------------------------------

    result.hidden = false;

    result.scrollIntoView({

        behavior: "smooth",

        block: "start"

    });

}


// ======================================================
// 18. ANALYZE VIDEO
// ======================================================

uploadForm.addEventListener("submit", async function (event) {

    event.preventDefault();

    if (isAnalyzing) return;

    clearMessage();

    resetResult();


    // ----------------------------------------------
    // VALIDATE INPUT
    // ----------------------------------------------

    if (currentSource === "Upload") {

        if (!selectedFile) {

            showMessage(
                "Please select a video before analyzing.",
                "error"
            );

            return;

        }

        const error = validateFile(selectedFile);

        if (error) {

            showMessage(error, "error");

            return;

        }

    }


    // ----------------------------------------------
    // URL VALIDATION
    // ----------------------------------------------

    let detectedSource = null;

    if (currentSource === "URL") {

        const url = videoUrl.value.trim();

        if (!url) {

            showMessage(
                "Please enter a video URL.",
                "error"
            );

            return;

        }

        detectedSource = detectVideoSource(url);

        if (!detectedSource) {

            showMessage(
                "Please enter a valid YouTube or Instagram URL.",
                "error"
            );

            return;

        }

        sourceType.value = detectedSource;

    }


    // ----------------------------------------------
    // PREPARE FORM DATA
    // ----------------------------------------------

    const formData = new FormData();

    if (currentSource === "Upload") {

        formData.append("video", selectedFile);

        formData.append("source_type", "Upload");

    }

    else {

        formData.append(
            "source_url",
            videoUrl.value.trim()
        );

        formData.append(
            "source_type",
            detectedSource
        );

    }


    // ----------------------------------------------
    // START ANALYSIS
    // ----------------------------------------------

    setLoading(true);

    showMessage(
        "Uploading and analyzing your video. Please wait...",
        "info"
    );


    try {

        // ------------------------------------------
        // SEND REQUEST TO FLASK BACKEND
        // ------------------------------------------

       const csrfToken = document
    .querySelector('meta[name="csrf-token"]')
    ?.getAttribute("content");

if (!csrfToken) {
    throw new Error(
        "Security token missing. Please refresh the page."
    );
}

const response = await fetch(
    CONFIG.uploadEndpoint,
    {
        method: "POST",

        headers: {
            "X-CSRFToken": csrfToken
        },

        body: formData
    }
);


        // ------------------------------------------
        // READ SERVER RESPONSE
        // ------------------------------------------

        const responseText = await response.text();

        let data;

        try {

            data = JSON.parse(responseText);

        } catch (error) {

            throw new Error(
                "Server returned an invalid response. Please check Flask backend."
            );

        }


        // ------------------------------------------
        // CHECK SERVER ERRORS
        // ------------------------------------------

        if (!response.ok || data.success === false) {

            throw new Error(
                data.message ||
                "Video analysis failed. Please try again."
            );

        }


        // ------------------------------------------
        // DISPLAY RESULT
        // ------------------------------------------

        displayResult(data);

        showMessage(
            data.message || "Video processing completed.",
            "success"
        );


    } catch (error) {

        console.error(
            "VeriSight Analysis Error:",
            error
        );

        showMessage(
            error.message ||
            "Something went wrong. Please try again.",
            "error"
        );

    }


    // ----------------------------------------------
    // STOP LOADING
    // ----------------------------------------------

    finally {

        setLoading(false);

    }

});


// ======================================================
// 19. ANALYZE ANOTHER VIDEO
// ======================================================

analyzeAnother.addEventListener("click", function () {

    clearSelectedVideo();

    videoUrl.value = "";

    switchTab("upload");

    resetResult();

    clearMessage();

    updateAnalyzeButton();

    document.getElementById("detector").scrollIntoView({

        behavior: "smooth",

        block: "start"

    });

});


// ======================================================
// 20. INITIALIZE APPLICATION
// ======================================================

function initializeApp() {

    resetResult();

    uploadPanel.hidden = false;

    urlPanel.hidden = true;

    uploadTab.classList.add("active");

    urlTab.classList.remove("active");

    uploadTab.setAttribute("aria-selected", "true");

    urlTab.setAttribute("aria-selected", "false");

    sourceType.value = "Upload";

    analyzeButton.disabled = true;

    console.log(
        "VeriSight AI Frontend Initialized Successfully."
    );

}


initializeApp();


// ======================================================
// END OF VERISIGHT AI FRONTEND CONTROLLER
// ======================================================
