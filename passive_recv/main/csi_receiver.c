#include "csi_receiver.h"

#include <stdio.h>
#include <string.h>
#include <inttypes.h>

#include "esp_wifi.h"
#include "esp_log.h"
#include "esp_err.h"

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#define CSI_MAX_LEN      384
#define CSI_QUEUE_LEN    128
#define CSI_LINE_MAX     2400

#define UDP_SEND 1

static const char *TAG = "CSI";

static QueueHandle_t csi_queue = NULL;
static uint32_t seq = 0;
static uint32_t dropped_packets = 0;
static uint8_t tx_bssid[6] = {0};
static uint8_t rx_mac[6] = {0};
static bool link_active;
static portMUX_TYPE link_lock = portMUX_INITIALIZER_UNLOCKED;

void csi_set_link(const uint8_t *bssid, const uint8_t *sta_mac)
{
    portENTER_CRITICAL(&link_lock);
    link_active = bssid != NULL;
    if (link_active) {
        memcpy(tx_bssid, bssid, sizeof(tx_bssid));
        memcpy(rx_mac, sta_mac, sizeof(rx_mac));
    }
    portEXIT_CRITICAL(&link_lock);
}

typedef struct {
    uint32_t seq;
    uint32_t timestamp_us;
    uint32_t dropped;

    int8_t   rssi;
    int8_t   noise_floor;

    uint8_t  channel;
    uint8_t  secondary_channel;
    uint8_t  sig_mode;
    uint8_t  mcs;
    uint8_t  cwb;
    uint8_t  stbc;
    uint8_t  first_word_invalid;

    uint16_t len;
    int8_t   buf[CSI_MAX_LEN];
} csi_packet_t;

static void wifi_csi_cb(void *ctx, wifi_csi_info_t *info)
{
    if (info == NULL || info->buf == NULL) {
        return;
    }

    portENTER_CRITICAL(&link_lock);
    bool from_ap = link_active &&
                   memcmp(info->mac, tx_bssid, sizeof(tx_bssid)) == 0 &&
                   memcmp(info->dmac, rx_mac, sizeof(rx_mac)) == 0;
    portEXIT_CRITICAL(&link_lock);
    if (!from_ap) {
        return;
    }

    if (info->len == 0 || info->len > CSI_MAX_LEN || info->len % 2 != 0) {
        dropped_packets++;
        return;
    }

    csi_packet_t pkt = {0};

    pkt.seq                = seq++;
    pkt.timestamp_us       = info->rx_ctrl.timestamp;
    pkt.rssi               = info->rx_ctrl.rssi;
    pkt.noise_floor        = info->rx_ctrl.noise_floor;
    pkt.channel            = info->rx_ctrl.channel;
    pkt.secondary_channel  = info->rx_ctrl.secondary_channel;
    pkt.sig_mode           = info->rx_ctrl.sig_mode;
    pkt.mcs                = info->rx_ctrl.mcs;
    pkt.cwb                = info->rx_ctrl.cwb;
    pkt.stbc               = info->rx_ctrl.stbc;
    pkt.first_word_invalid = info->first_word_invalid ? 1 : 0;
    pkt.len                = info->len;
    pkt.dropped            = dropped_packets;

    memcpy(pkt.buf, info->buf, pkt.len);

    // Never block the Wi-Fi task.
    if (xQueueSend(csi_queue, &pkt, 0) != pdTRUE) {
        dropped_packets++;
    }
}

#ifdef UART_PRINT
static void csi_print_task(void *arg)
{
    csi_packet_t pkt;
    static char line[CSI_LINE_MAX];

    while (1) {
        if (xQueueReceive(csi_queue, &pkt, portMAX_DELAY) == pdTRUE) {

            int pos = snprintf(
                line,
                sizeof(line),
                "CSI_DATA,%" PRIu32 ",%" PRIu32 ",%d,%d,%u,%u,%u,%u,%u,%u,%u,%u,%" PRIu32 ",\"[",
                pkt.seq,
                pkt.timestamp_us,
                pkt.rssi,
                pkt.noise_floor,
                (unsigned)pkt.channel,
                (unsigned)pkt.secondary_channel,
                (unsigned)pkt.sig_mode,
                (unsigned)pkt.mcs,
                (unsigned)pkt.cwb,
                (unsigned)pkt.stbc,
                (unsigned)pkt.len,
                (unsigned)pkt.first_word_invalid,
                pkt.dropped);

            if (pos < 0 || pos >= (int)sizeof(line)) {
                continue;
            }

            for (int i = 0; i < pkt.len; i++) {
                int written = snprintf(
                    line + pos,
                    sizeof(line) - pos,
                    "%d%s",
                    pkt.buf[i],
                    (i < pkt.len - 1) ? "," : "");

                if (written < 0 || written >= (int)(sizeof(line) - pos)) {
                    pos = -1;
                    break;
                }

                pos += written;
            }

            if (pos < 0) {
                continue;
            }

            snprintf(line + pos, sizeof(line) - pos, "]\"\n");
            fputs(line, stdout);
        }
    }
}
#elif UDP_SEND
static void udp_send_task(void *arg){

}
#endif


void csi_init(void)
{
    // ESP32 HT20: separate LLTF and HT-LTF fields.
    // This matches Espressif's standard legacy/HT CSI configuration.
    wifi_csi_config_t config = {
        .lltf_en = true,
        .htltf_en = true,
        .stbc_htltf2_en = false,
        .ltf_merge_en = false,
        .channel_filter_en = true,
        .manu_scale = false,
        .shift = false,
    };

    csi_queue = xQueueCreate(CSI_QUEUE_LEN, sizeof(csi_packet_t));
    ESP_ERROR_CHECK(csi_queue == NULL ? ESP_ERR_NO_MEM : ESP_OK);
    ESP_ERROR_CHECK(xTaskCreate(csi_print_task, "csi_print", 4096, NULL, 3, NULL)
                    == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
    ESP_LOGI(TAG, "CSI enabled successfully");
}
