#include <errno.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "nvs_flash.h"

#define WIFI_SSID "Neko_AP"
#define WIFI_PASSWORD "12345678"
#define WIFI_CHANNEL 6
#define UDP_PORT 3333
#define SEND_INTERVAL_MS 40

static const char *TAG = "CSI_TX";
static const uint8_t ap_mac[] = {0x02, 0x48, 0x41, 0x52, 0x00, 0x01};

static void start_ap(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_t *ap = esp_netif_create_default_wifi_ap();
    // All three boards use static addresses.
    ESP_ERROR_CHECK(esp_netif_dhcps_stop(ap));
    const esp_netif_ip_info_t address = {
        .ip.addr = ESP_IP4TOADDR(192, 168, 4, 1),
        .gw.addr = ESP_IP4TOADDR(192, 168, 4, 1),
        .netmask.addr = ESP_IP4TOADDR(255, 255, 255, 0),
    };
    ESP_ERROR_CHECK(esp_netif_set_ip_info(ap, &address));

    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_AP, ap_mac));
    wifi_config_t wifi = {
        .ap = {
            .ssid = WIFI_SSID,
            .password = WIFI_PASSWORD,
            .channel = WIFI_CHANNEL,
            .authmode = WIFI_AUTH_WPA2_PSK,
            .max_connection = 2,
        },
    };
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &wifi));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_AP, WIFI_BW20));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_LOGI(TAG, "%s started at 192.168.4.1 on channel %d", WIFI_SSID, WIFI_CHANNEL);
}

static void send_probes(void)
{
    const int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        ESP_LOGE(TAG, "UDP socket failed: errno=%d", errno);
        return;
    }

    const struct sockaddr_in receivers[] = {
        {.sin_family = AF_INET, .sin_port = htons(UDP_PORT),
         .sin_addr.s_addr = ESP_IP4TOADDR(192, 168, 4, 2)},
        {.sin_family = AF_INET, .sin_port = htons(UDP_PORT),
         .sin_addr.s_addr = ESP_IP4TOADDR(192, 168, 4, 3)},
    };
    char probe[256];
    memset(probe, 'A', sizeof(probe));

    ESP_LOGI(TAG, "UDP targets 192.168.4.2 and 192.168.4.3 on port %d", UDP_PORT);
    TickType_t last = xTaskGetTickCount();
    for (;;) {
        for (size_t i = 0; i < sizeof(receivers) / sizeof(receivers[0]); i++) {
            if (sendto(sock, probe, sizeof(probe), MSG_DONTWAIT,
                       (const struct sockaddr *)&receivers[i], sizeof(receivers[i])) < 0) {
                ESP_LOGD(TAG, "Send to RX%u failed: errno=%d", (unsigned)i + 1, errno);
            }
        }
        vTaskDelayUntil(&last, pdMS_TO_TICKS(SEND_INTERVAL_MS));
    }
}

void app_main(void)
{
    esp_err_t error = nvs_flash_init();
    if (error == ESP_ERR_NVS_NO_FREE_PAGES || error == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        error = nvs_flash_init();
    }
    ESP_ERROR_CHECK(error);
    start_ap();
    send_probes();
}
