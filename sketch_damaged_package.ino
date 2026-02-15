/* Edge Impulse Arduino examples
 * Copyright (c) 2022 EdgeImpulse Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/* =========================================================================
 *  ESP32-CAM  –  WiFi AP  +  MJPEG streaming  +  Edge Impulse inference
 *  Board : AI Thinker ESP32-CAM (with PSRAM)
 *  Model : damaged-box-c  (classification: "damaged" / "undamaged", 96×96)
 *
 *  Architecture — TWO separate HTTP servers (Espressif best-practice):
 *    • Port 80  — dashboard HTML + /inference JSON   (non-blocking)
 *    • Port 81  — /stream  MJPEG                      (blocking, own task)
 *  This ensures the MJPEG stream never blocks the inference API.
 * ========================================================================= */

// Tested with ESP32 Arduino Core 2.0.x
// https://github.com/espressif/arduino-esp32/releases

/* Includes ---------------------------------------------------------------- */
#include <damaged-box-c_inferencing.h>
#include "edge-impulse-sdk/dsp/image/image.hpp"

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>

/* ---- Camera model: AI Thinker ESP32-CAM -------------------------------- */
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

/* ---- WiFi Access-Point settings ---------------------------------------- */
const char *AP_SSID     = "DamagedBoxCam";
const char *AP_PASS     = "";          // open network (set a password if needed)
const int   AP_CHANNEL  = 1;
const int   AP_MAX_CONN = 2;

/* ---- Camera / frame constants ------------------------------------------ */
#define EI_CAMERA_RAW_FRAME_BUFFER_COLS  320
#define EI_CAMERA_RAW_FRAME_BUFFER_ROWS  240
#define EI_CAMERA_FRAME_BYTE_SIZE        3

/* ---- Built-in flash LED ------------------------------------------------ */
#define FLASH_GPIO_NUM  4

/* ---- MJPEG stream boundary (port 81) ----------------------------------- */
#define PART_BOUNDARY "123456789000000000000987654321"
static const char *_STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *_STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *_STREAM_PART =
    "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

/* ---- Private variables -------------------------------------------------- */
static bool debug_nn       = false;
static bool is_initialised = false;

// Persistent RGB888 buffer in PSRAM (allocated once)
static uint8_t *snapshot_buf = nullptr;

// Latest inference result (shared between inference loop & API handler)
typedef struct {
    char   label[32];
    float  confidence;
    int    dsp_ms;
    int    cls_ms;
    int    anomaly_ms;
} inference_result_t;

static volatile inference_result_t last_result;
static SemaphoreHandle_t result_mutex;

// Two HTTP server handles
static httpd_handle_t httpd_app    = NULL;  // port 80: HTML + JSON
static httpd_handle_t httpd_stream = NULL;  // port 81: MJPEG

/* ---- Camera config ------------------------------------------------------ */
static camera_config_t camera_config = {
    .pin_pwdn  = PWDN_GPIO_NUM,
    .pin_reset = RESET_GPIO_NUM,
    .pin_xclk  = XCLK_GPIO_NUM,
    .pin_sscb_sda = SIOD_GPIO_NUM,
    .pin_sscb_scl = SIOC_GPIO_NUM,

    .pin_d7 = Y9_GPIO_NUM,
    .pin_d6 = Y8_GPIO_NUM,
    .pin_d5 = Y7_GPIO_NUM,
    .pin_d4 = Y6_GPIO_NUM,
    .pin_d3 = Y5_GPIO_NUM,
    .pin_d2 = Y4_GPIO_NUM,
    .pin_d1 = Y3_GPIO_NUM,
    .pin_d0 = Y2_GPIO_NUM,
    .pin_vsync = VSYNC_GPIO_NUM,
    .pin_href  = HREF_GPIO_NUM,
    .pin_pclk  = PCLK_GPIO_NUM,

    .xclk_freq_hz = 20000000,
    .ledc_timer   = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,

    .pixel_format = PIXFORMAT_JPEG,
    .frame_size   = FRAMESIZE_QVGA,   // 320×240

    .jpeg_quality = 10,
    .fb_count     = 2,
    .fb_location  = CAMERA_FB_IN_PSRAM,
    .grab_mode    = CAMERA_GRAB_LATEST,
};

/* ---- Forward declarations ----------------------------------------------- */
bool ei_camera_init(void);
void ei_camera_deinit(void);
bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_buf);
static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr);
void startServers(void);

/* ======================================================================== */
/*  EMBEDDED WEB PAGE                                                        */
/*  NOTE: the stream <img> points to port 81 on the same host               */
/* ======================================================================== */
static const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Damaged Box Detector</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',system-ui,sans-serif;background:#0f1117;color:#e4e4e7;
     min-height:100vh;display:flex;flex-direction:column;align-items:center}
header{width:100%;padding:18px 0;text-align:center;
       background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);
       border-bottom:1px solid #2a2d3a}
header h1{font-size:1.4rem;font-weight:600;letter-spacing:.5px;
           background:linear-gradient(90deg,#60a5fa,#a78bfa);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent}
header p{font-size:.78rem;color:#71717a;margin-top:4px}
.container{display:flex;flex-wrap:wrap;justify-content:center;gap:20px;
           padding:24px 16px;max-width:900px;width:100%}
.card{background:#1a1d27;border:1px solid #2a2d3a;border-radius:14px;
      overflow:hidden;flex:1;min-width:280px}
.card-header{padding:12px 16px;border-bottom:1px solid #2a2d3a;
             font-size:.85rem;font-weight:600;color:#a1a1aa;
             display:flex;align-items:center;gap:8px}
.card-header .dot{width:8px;height:8px;border-radius:50%;background:#3b82f6;
                  animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

/* --- Stream card with freeze overlay --- */
.stream-wrap{position:relative;width:100%;background:#000;
             display:flex;align-items:center;justify-content:center;
             min-height:240px;overflow:hidden;
             transition:box-shadow .2s}
.stream-wrap img{width:100%;display:block}
.freeze-overlay{position:absolute;inset:0;display:none;
                border:4px solid #ef4444;border-radius:4px;
                pointer-events:none;z-index:10;
                box-shadow:inset 0 0 40px rgba(239,68,68,.35)}
.freeze-overlay .alert-badge{position:absolute;top:12px;left:50%;
                transform:translateX(-50%);
                background:rgba(220,38,38,.92);color:#fff;
                padding:6px 18px;border-radius:6px;font-weight:700;
                font-size:.95rem;letter-spacing:1px;
                animation:alertPop .25s ease-out}
@keyframes alertPop{0%{transform:translateX(-50%) scale(.7);opacity:0}
                    100%{transform:translateX(-50%) scale(1);opacity:1}}
.freeze-overlay.active{display:block}

/* --- Inference result card --- */
.results{padding:20px}
.result-label{font-size:2rem;font-weight:700;text-align:center;
              margin-bottom:14px;transition:color .3s}
.result-label.damaged{color:#ef4444}
.result-label.undamaged{color:#22c55e}
.conf-bar-wrap{background:#27272a;border-radius:8px;height:18px;
               overflow:hidden;margin-bottom:18px;position:relative}
.conf-bar{height:100%;border-radius:8px;transition:width .4s ease,background .3s;
          min-width:2%}
.conf-bar.damaged{background:linear-gradient(90deg,#dc2626,#f87171)}
.conf-bar.undamaged{background:linear-gradient(90deg,#16a34a,#4ade80)}
.conf-text{position:absolute;right:8px;top:0;line-height:18px;
           font-size:.7rem;font-weight:600;color:#fff}
.timing{display:flex;gap:12px;justify-content:center;flex-wrap:wrap}
.timing .chip{background:#27272a;border-radius:8px;padding:8px 14px;
              text-align:center;min-width:80px}
.timing .chip .val{font-size:1.1rem;font-weight:700;color:#60a5fa}
.timing .chip .lbl{font-size:.65rem;color:#71717a;margin-top:2px}

/* --- Statistics card --- */
.stats-body{padding:20px;display:flex;align-items:center;gap:20px;
            justify-content:center;flex-wrap:wrap}
.pie-wrap{position:relative;width:110px;height:110px;flex-shrink:0}
.pie-wrap svg{width:100%;height:100%;transform:rotate(-90deg)}
.pie-center{position:absolute;inset:0;display:flex;flex-direction:column;
            align-items:center;justify-content:center}
.pie-center .total-val{font-size:1.6rem;font-weight:700;color:#e4e4e7}
.pie-center .total-lbl{font-size:.6rem;color:#71717a}
.stat-rows{display:flex;flex-direction:column;gap:10px}
.stat-row{display:flex;align-items:center;gap:10px}
.stat-dot{width:12px;height:12px;border-radius:50%;flex-shrink:0}
.stat-dot.dmg{background:#ef4444}
.stat-dot.ok{background:#22c55e}
.stat-info .stat-val{font-size:1.2rem;font-weight:700}
.stat-info .stat-lbl{font-size:.68rem;color:#71717a}
.stat-info .dmg-text{color:#ef4444}
.stat-info .ok-text{color:#22c55e}
.reset-btn{margin-top:8px;background:#27272a;border:1px solid #3a3a3a;
           color:#a1a1aa;padding:5px 14px;border-radius:6px;font-size:.7rem;
           cursor:pointer;transition:background .2s}
.reset-btn:hover{background:#333;color:#e4e4e7}

/* --- Footer status bar --- */
.status-bar{width:100%;text-align:center;padding:10px;font-size:.72rem;color:#52525b}
.status-bar span{color:#22c55e}
</style>
</head>
<body>
<header>
  <h1>&#128230; Damaged Box Detector</h1>
  <p>Edge Impulse &middot; ESP32-CAM &middot; Real-time Inference</p>
</header>

<div class="container">
  <!-- Live camera feed card -->
  <div class="card">
    <div class="card-header"><span class="dot"></span> Live Camera Feed</div>
    <div class="stream-wrap" id="streamWrap">
      <img id="stream" alt="Camera stream">
      <div class="freeze-overlay" id="freezeOverlay">
        <div class="alert-badge">&#9888; DAMAGED</div>
      </div>
    </div>
  </div>

  <!-- Inference result card -->
  <div class="card">
    <div class="card-header"><span class="dot"></span> Inference Result</div>
    <div class="results">
      <div class="result-label" id="label">--</div>
      <div class="conf-bar-wrap">
        <div class="conf-bar" id="confBar" style="width:0%"></div>
        <span class="conf-text" id="confText">0%</span>
      </div>
      <div class="timing">
        <div class="chip"><div class="val" id="dspMs">-</div><div class="lbl">DSP (ms)</div></div>
        <div class="chip"><div class="val" id="clsMs">-</div><div class="lbl">Classification (ms)</div></div>
        <div class="chip"><div class="val" id="anomMs">-</div><div class="lbl">Anomaly (ms)</div></div>
      </div>
    </div>
  </div>
</div>

<!-- Statistics card (full width row) -->
<div class="container" style="padding-top:0">
  <div class="card" style="max-width:440px">
    <div class="card-header"><span class="dot"></span> Detection Statistics</div>
    <div class="stats-body">
      <div class="pie-wrap">
        <svg viewBox="0 0 36 36">
          <circle cx="18" cy="18" r="15.9" fill="none" stroke="#27272a" stroke-width="3.8"/>
          <circle id="pieOk" cx="18" cy="18" r="15.9" fill="none"
                  stroke="#22c55e" stroke-width="3.8"
                  stroke-dasharray="0 100" stroke-linecap="round"/>
          <circle id="pieDmg" cx="18" cy="18" r="15.9" fill="none"
                  stroke="#ef4444" stroke-width="3.8"
                  stroke-dasharray="0 100" stroke-linecap="round"/>
        </svg>
        <div class="pie-center">
          <span class="total-val" id="totalVal">0</span>
          <span class="total-lbl">TOTAL</span>
        </div>
      </div>
      <div>
        <div class="stat-rows">
          <div class="stat-row">
            <span class="stat-dot dmg"></span>
            <div class="stat-info">
              <div class="stat-val dmg-text" id="dmgCount">0</div>
              <div class="stat-lbl">Damaged</div>
            </div>
          </div>
          <div class="stat-row">
            <span class="stat-dot ok"></span>
            <div class="stat-info">
              <div class="stat-val ok-text" id="okCount">0</div>
              <div class="stat-lbl">Undamaged</div>
            </div>
          </div>
        </div>
        <button class="reset-btn" id="resetBtn">Reset Counters</button>
      </div>
    </div>
  </div>
</div>

<div class="status-bar">Connected to <span>DamagedBoxCam</span> &bull; &#128264; Audio alerts enabled</div>

<script>
/* ---- Stream setup ---- */
(function(){
  var host=window.location.hostname;
  document.getElementById('stream').src='http://'+host+':81/stream';
})();

/* ---- State ---- */
var damaged=0, undamaged=0;
var freezeTimer=null;
var alertCooldown=false;
var audioCtx=null;

/* ---- Stable-state detection ---- */
var STABLE_POLLS=3;    // consecutive polls needed to confirm a box
var streakLabel='';    // label being tracked in current streak
var streakCount=0;     // how many consecutive polls for streakLabel
var streakCounted=false; // true once this streak has been counted

/* ---- Web Audio beep ---- */
function beep(){
  if(alertCooldown) return;
  alertCooldown=true;
  setTimeout(function(){alertCooldown=false;},2000);

  try{
    if(!audioCtx) audioCtx=new(window.AudioContext||window.webkitAudioContext)();
    var osc=audioCtx.createOscillator();
    var gain=audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.type='square';
    osc.frequency.value=880;
    gain.gain.value=0.15;
    osc.start();
    gain.gain.exponentialRampToValueAtTime(0.001,audioCtx.currentTime+0.3);
    osc.stop(audioCtx.currentTime+0.3);
  }catch(e){}
}

/* ---- Freeze frame overlay ---- */
function showFreeze(){
  var ov=document.getElementById('freezeOverlay');
  ov.classList.add('active');
  if(freezeTimer) clearTimeout(freezeTimer);
  freezeTimer=setTimeout(function(){ov.classList.remove('active');},2000);
}

/* ---- Update pie chart ---- */
function updatePie(){
  var total=damaged+undamaged;
  document.getElementById('totalVal').textContent=total;
  document.getElementById('dmgCount').textContent=damaged;
  document.getElementById('okCount').textContent=undamaged;
  if(total===0){
    document.getElementById('pieOk').setAttribute('stroke-dasharray','0 100');
    document.getElementById('pieDmg').setAttribute('stroke-dasharray','0 100');
    return;
  }
  var okPct=(undamaged/total)*100;
  var dmgPct=(damaged/total)*100;
  document.getElementById('pieOk').setAttribute('stroke-dasharray',okPct+' '+(100-okPct));
  document.getElementById('pieDmg').setAttribute('stroke-dasharray',dmgPct+' '+(100-dmgPct));
  document.getElementById('pieDmg').setAttribute('stroke-dashoffset','-'+okPct);
}

/* ---- Reset button ---- */
document.getElementById('resetBtn').addEventListener('click',function(){
  damaged=0;undamaged=0;streakLabel='';streakCount=0;streakCounted=false;updatePie();
});

/* ---- Poll inference ---- */
function poll(){
  fetch('/inference').then(function(r){return r.json()}).then(function(d){
    var lbl=document.getElementById('label');
    var bar=document.getElementById('confBar');
    var txt=document.getElementById('confText');
    lbl.textContent=d.label.charAt(0).toUpperCase()+d.label.slice(1);
    var cls=d.label==='damaged'?'damaged':'undamaged';
    lbl.className='result-label '+cls;
    bar.className='conf-bar '+cls;
    var pct=Math.round(d.confidence*100);
    bar.style.width=pct+'%';
    txt.textContent=pct+'%';
    document.getElementById('dspMs').textContent=d.dsp_ms;
    document.getElementById('clsMs').textContent=d.cls_ms;
    document.getElementById('anomMs').textContent=d.anomaly_ms;

    /* ---- Stable-state counting ---- */
    if(d.confidence>0.6 && d.label===streakLabel){
      /* Same label, above threshold — extend the streak */
      streakCount++;
    } else if(d.confidence>0.6){
      /* New label above threshold — start a fresh streak */
      streakLabel=d.label;
      streakCount=1;
      streakCounted=false;
    } else {
      /* Confidence dropped (box leaving / gap) — reset streak */
      streakCount=0;
      streakCounted=false;
    }

    /* Count once the streak reaches STABLE_POLLS consecutive hits */
    if(streakCount>=STABLE_POLLS && !streakCounted){
      if(streakLabel==='damaged'){damaged++;beep();showFreeze();}
      else{undamaged++;}
      streakCounted=true;
      updatePie();
    }
  }).catch(function(){});
  setTimeout(poll,500);
}
poll();
</script>
</body>
</html>
)rawliteral";

/* ======================================================================== */
/*  HTTP HANDLERS                                                            */
/* ======================================================================== */

// GET /  → dashboard HTML  (port 80)
static esp_err_t index_handler(httpd_req_t *req)
{
    httpd_resp_set_type(req, "text/html");
    return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

// GET /inference  → JSON result  (port 80)
static esp_err_t inference_handler(httpd_req_t *req)
{
    char json[192];

    if (xSemaphoreTake(result_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
        snprintf(json, sizeof(json),
            "{\"label\":\"%s\",\"confidence\":%.4f,\"dsp_ms\":%d,\"cls_ms\":%d,\"anomaly_ms\":%d}",
            (const char *)last_result.label,
            last_result.confidence,
            last_result.dsp_ms,
            last_result.cls_ms,
            last_result.anomaly_ms);
        xSemaphoreGive(result_mutex);
    } else {
        snprintf(json, sizeof(json),
            "{\"label\":\"busy\",\"confidence\":0,\"dsp_ms\":0,\"cls_ms\":0,\"anomaly_ms\":0}");
    }

    httpd_resp_set_type(req, "application/json");
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    return httpd_resp_send(req, json, strlen(json));
}

// GET /stream  → MJPEG  (port 81 — runs in its own server task)
static esp_err_t stream_handler(httpd_req_t *req)
{
    esp_err_t res = ESP_OK;
    char part_buf[64];

    httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
    httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
    httpd_resp_set_hdr(req, "X-Framerate", "15");

    while (true) {
        camera_fb_t *fb = esp_camera_fb_get();
        if (!fb) {
            Serial.println("Stream: frame capture failed");
            res = ESP_FAIL;
            break;
        }

        size_t hlen = snprintf(part_buf, sizeof(part_buf),
                               _STREAM_PART, fb->len);

        res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY,
                                    strlen(_STREAM_BOUNDARY));
        if (res == ESP_OK)
            res = httpd_resp_send_chunk(req, part_buf, hlen);
        if (res == ESP_OK)
            res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);

        esp_camera_fb_return(fb);

        if (res != ESP_OK) break;   // client disconnected

        vTaskDelay(pdMS_TO_TICKS(33));  // ~30 fps cap
    }

    return res;
}

/* ---- Start both HTTP servers ------------------------------------------- */
void startServers(void)
{
    /* --- Server 1 : App (port 80) – dashboard + inference API --- */
    httpd_config_t app_config  = HTTPD_DEFAULT_CONFIG();
    app_config.server_port     = 80;
    app_config.ctrl_port       = 32768;
    app_config.max_uri_handlers = 3;

    httpd_uri_t index_uri = {
        .uri = "/", .method = HTTP_GET,
        .handler = index_handler, .user_ctx = NULL
    };
    httpd_uri_t inference_uri = {
        .uri = "/inference", .method = HTTP_GET,
        .handler = inference_handler, .user_ctx = NULL
    };

    if (httpd_start(&httpd_app, &app_config) == ESP_OK) {
        httpd_register_uri_handler(httpd_app, &index_uri);
        httpd_register_uri_handler(httpd_app, &inference_uri);
        Serial.println("App server started on port 80");
    } else {
        Serial.println("ERR: Failed to start app server!");
    }

    /* --- Server 2 : Stream (port 81) – MJPEG only --- */
    httpd_config_t stream_config  = HTTPD_DEFAULT_CONFIG();
    stream_config.server_port     = 81;
    stream_config.ctrl_port       = 32769;
    stream_config.max_uri_handlers = 1;
    stream_config.stack_size       = 8192;

    httpd_uri_t stream_uri = {
        .uri = "/stream", .method = HTTP_GET,
        .handler = stream_handler, .user_ctx = NULL
    };

    if (httpd_start(&httpd_stream, &stream_config) == ESP_OK) {
        httpd_register_uri_handler(httpd_stream, &stream_uri);
        Serial.println("Stream server started on port 81");
    } else {
        Serial.println("ERR: Failed to start stream server!");
    }
}

/* ======================================================================== */
/*  SETUP                                                                    */
/* ======================================================================== */
void setup()
{
    Serial.begin(115200);
    Serial.println("\n=== Damaged-Box Detector – ESP32-CAM ===");

    // Turn off the bright flash LED
    pinMode(FLASH_GPIO_NUM, OUTPUT);
    digitalWrite(FLASH_GPIO_NUM, LOW);

    // Create mutex for shared inference result
    result_mutex = xSemaphoreCreateMutex();

    // ---- Camera init ----
    if (!ei_camera_init()) {
        Serial.println("ERR: Camera init failed!");
        while (1) delay(1000);
    }
    Serial.println("Camera initialised");

    // ---- Allocate persistent RGB888 buffer in PSRAM ----
    snapshot_buf = (uint8_t *)ps_malloc(
        EI_CAMERA_RAW_FRAME_BUFFER_COLS *
        EI_CAMERA_RAW_FRAME_BUFFER_ROWS *
        EI_CAMERA_FRAME_BYTE_SIZE);
    if (!snapshot_buf) {
        Serial.println("ERR: Failed to allocate snapshot buffer in PSRAM!");
        while (1) delay(1000);
    }
    Serial.printf("Snapshot buffer allocated: %d bytes (PSRAM)\n",
        EI_CAMERA_RAW_FRAME_BUFFER_COLS * EI_CAMERA_RAW_FRAME_BUFFER_ROWS * EI_CAMERA_FRAME_BYTE_SIZE);

    // ---- WiFi Access-Point ----
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASS, AP_CHANNEL, 0, AP_MAX_CONN);
    delay(300);
    Serial.printf("WiFi AP started — SSID: %s\n", AP_SSID);
    Serial.printf("Dashboard : http://%s\n", WiFi.softAPIP().toString().c_str());
    Serial.printf("Stream    : http://%s:81/stream\n", WiFi.softAPIP().toString().c_str());

    // ---- Start both HTTP servers ----
    startServers();

    Serial.println("Inference loop running on Core 1\n");
}

/* ======================================================================== */
/*  LOOP  –  runs on Core 1:  capture → infer → update result               */
/* ======================================================================== */
void loop()
{
    // Small yield so the watchdog is happy
    delay(1);

    // ---- Capture ----
    if (!ei_camera_capture(
            (size_t)EI_CLASSIFIER_INPUT_WIDTH,
            (size_t)EI_CLASSIFIER_INPUT_HEIGHT,
            snapshot_buf)) {
        ei_printf("Failed to capture image\r\n");
        return;
    }

    // ---- Prepare signal ----
    ei::signal_t signal;
    signal.total_length = EI_CLASSIFIER_INPUT_WIDTH * EI_CLASSIFIER_INPUT_HEIGHT;
    signal.get_data = &ei_camera_get_data;

    // ---- Run classifier ----
    ei_impulse_result_t result = { 0 };
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, debug_nn);
    if (err != EI_IMPULSE_OK) {
        ei_printf("ERR: Failed to run classifier (%d)\n", err);
        return;
    }

    // ---- Find best classification label ----
    float best_val = 0.0f;
    const char *best_label = "unknown";
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        if (result.classification[i].value > best_val) {
            best_val   = result.classification[i].value;
            best_label = ei_classifier_inferencing_categories[i];
        }
    }

    // ---- Update shared result (mutex-protected) ----
    if (xSemaphoreTake(result_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        strncpy((char *)last_result.label, best_label, sizeof(last_result.label) - 1);
        last_result.confidence = best_val;
        last_result.dsp_ms     = result.timing.dsp;
        last_result.cls_ms     = result.timing.classification;
        last_result.anomaly_ms = result.timing.anomaly;
        xSemaphoreGive(result_mutex);
    }

    // ---- Serial logging ----
    ei_printf("Predictions (DSP: %d ms, Cls: %d ms, Anomaly: %d ms): ",
              result.timing.dsp, result.timing.classification, result.timing.anomaly);
    for (uint16_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        ei_printf(" %s: %.5f", ei_classifier_inferencing_categories[i],
                  result.classification[i].value);
    }
    ei_printf("\n");
}

/* ======================================================================== */
/*  CAMERA FUNCTIONS                                                         */
/* ======================================================================== */

bool ei_camera_init(void)
{
    if (is_initialised) return true;

    esp_err_t err = esp_camera_init(&camera_config);
    if (err != ESP_OK) {
        Serial.printf("Camera init failed with error 0x%x\n", err);
        return false;
    }

    sensor_t *s = esp_camera_sensor_get();
    if (s->id.PID == OV3660_PID) {
        s->set_vflip(s, 1);
        s->set_brightness(s, 1);
        s->set_saturation(s, 0);
    }

    is_initialised = true;
    return true;
}

void ei_camera_deinit(void)
{
    esp_err_t err = esp_camera_deinit();
    if (err != ESP_OK) {
        ei_printf("Camera deinit failed\n");
        return;
    }
    is_initialised = false;
}

bool ei_camera_capture(uint32_t img_width, uint32_t img_height, uint8_t *out_buf)
{
    if (!is_initialised) {
        ei_printf("ERR: Camera is not initialized\r\n");
        return false;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ei_printf("Camera capture failed\n");
        return false;
    }

    bool converted = fmt2rgb888(fb->buf, fb->len, PIXFORMAT_JPEG, out_buf);
    esp_camera_fb_return(fb);

    if (!converted) {
        ei_printf("Conversion failed\n");
        return false;
    }

    bool do_resize = (img_width  != EI_CAMERA_RAW_FRAME_BUFFER_COLS) ||
                     (img_height != EI_CAMERA_RAW_FRAME_BUFFER_ROWS);

    if (do_resize) {
        ei::image::processing::crop_and_interpolate_rgb888(
            out_buf,
            EI_CAMERA_RAW_FRAME_BUFFER_COLS,
            EI_CAMERA_RAW_FRAME_BUFFER_ROWS,
            out_buf,
            img_width,
            img_height);
    }

    return true;
}

static int ei_camera_get_data(size_t offset, size_t length, float *out_ptr)
{
    size_t pixel_ix    = offset * 3;
    size_t pixels_left = length;
    size_t out_ptr_ix  = 0;

    while (pixels_left != 0) {
        // Swap BGR → RGB  (esp32-camera bug workaround)
        out_ptr[out_ptr_ix] = (snapshot_buf[pixel_ix + 2] << 16) +
                              (snapshot_buf[pixel_ix + 1] << 8) +
                               snapshot_buf[pixel_ix];
        out_ptr_ix++;
        pixel_ix += 3;
        pixels_left--;
    }
    return 0;
}

/* ---- Sensor guard ------------------------------------------------------- */
#if !defined(EI_CLASSIFIER_SENSOR) || EI_CLASSIFIER_SENSOR != EI_CLASSIFIER_SENSOR_CAMERA
#error "Invalid model for current sensor"
#endif
