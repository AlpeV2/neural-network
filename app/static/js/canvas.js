
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
ctx.fillStyle = "#FFFFFF";
ctx.fillRect(0, 0, canvas.width, canvas.height);
let isDrawing = false;
let lastX = 0;
let lastY = 0;

canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', (e) => stopDrawing(e));
canvas.addEventListener('mouseout', stopDrawingMouseOut);
document.getElementById('clear').addEventListener('click', clearCanvas);
document.getElementById('colorPalette').addEventListener('click', changeColor);


function startDrawing(e) {
    isDrawing = true;
    [lastX, lastY] = [e.offsetX, e.offsetY];
    ctx.beginPath();
}

function draw(e) {
    if (!isDrawing) return;
    ctx.lineWidth = document.getElementById('brushSize').value;
    ctx.strokeStyle = document.getElementById('color').value;
    
    ctx.fillStyle = ctx.strokeStyle; // Set fill color to match stroke color
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    //ctx.moveTo(lastX, lastY);
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();

    if (document.getElementById('fill').checked) {
        ctx.fillStyle = document.getElementById('color').value;
        ctx.fill();
    }
    [lastX, lastY] = [e.offsetX, e.offsetY];
}



function stopDrawing(e) {
    isDrawing = false;
    save();
}

function stopDrawingMouseOut(e) {
    //isDrawing = false;
}

function clearCanvas() {
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function rgbToHex(rgb) {
    // Récupérer les valeurs de rouge, vert et bleu
    var values = rgb.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/);
    if (!values) return rgb; // Retourner la couleur d'origine si le format n'est pas valide
    var r = parseInt(values[1]);
    var g = parseInt(values[2]);
    var b = parseInt(values[3]);
    // Convertir chaque composante en hexadécimal et les concaténer
    var hex = "#" + componentToHex(r) + componentToHex(g) + componentToHex(b);
    return hex;
}

function componentToHex(c) {
    var hex = c.toString(16);
    return hex.length == 1 ? "0" + hex : hex;
}



function changeColor(e) {
    if (e.target.classList.contains('colorOption')) {
        ctx.strokeStyle = e.target.style.backgroundColor;
        let couleur = e.target.style.backgroundColor;
        document.getElementById('color').value = rgbToHex(couleur);
    }
}

function save() {
    //document.getElementById("canvas").style.border = "2px solid";
    var img = canvas.toDataURL("image/jpeg");
    //document.getElementById("canvas").src = img;
    document.getElementById("imageOutput").src = img;
    var imageData = canvas.toDataURL();
    document.getElementById('image_data').value = imageData;
    //document.getElementById("download-link").click();
}

function save_on_pc()
{
    document.getElementById("canvasimg").style.border = "2px solid";
    var dataURL = canvas.toDataURL("image/jpeg");
    document.getElementById("canvasimg").src = dataURL;
    document.getElementById("download-link").href = dataURL;
    document.getElementById("download-link").click();
}



window.onload = function() {
    
    const gallerie = document.querySelector(".gallery");
    const l = gallerie.querySelectorAll(".image-container");
    for (const i of l) {
        let img = i.querySelector("img");
        let label = i.querySelector(".image-name").textContent;
        i.addEventListener("click",() => pokemonToImgRef(img.src,label));
    }
    save();
};

function pokemonToImgRef(image,label) {
    //console.log(image);
    const imgRef = document.querySelector("#imageRef");
    const labelRef = document.querySelector("#labelRef");
    imgRef.src = image;
    labelRef.textContent = label;
}