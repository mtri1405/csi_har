#include "wifi_sta.h"
#include "csi_receiver.h"

#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "lwip/ip_addr.h"
#include "nvs_flash.h"
#include "ping/ping_sock.h"
#include "sdkconfig.h"

static const char *TAG = "WIFI_STA";
static esp_ping_handle_t gateway_ping;

static void stop_gateway_ping(void)
{
    if (gateway_ping != NULL) {
        esp_ping_stop(gateway_ping);
        esp_ping_delete_session(gateway_ping);
        gateway_ping = NULL;
    }
}

static void start_gateway_ping(const esp_netif_ip_info_t *ip_info)
{
    stop_gateway_ping();
    if (ip_info->gw.addr == 0) {
        ESP_LOGW(TAG, "DHCP supplied no IPv4 gateway");
        return;
    }

    // The ping task schedules in FreeRTOS ticks. Round to the closest period.
    const unsigned hz = CONFIG_CSI_PROBE_RATE_HZ;
    unsigned ticks = (configTICK_RATE_HZ + hz / 2) / hz;
    if (ticks == 0) {
        ticks = 1;
    }
    const unsigned interval_ms = (ticks * 1000 + configTICK_RATE_HZ - 1) /
                                 configTICK_RATE_HZ;
    esp_ping_config_t config = ESP_PING_DEFAULT_CONFIG();
    ip_addr_set_ip4_u32(&config.target_addr, ip_info->gw.addr);
    config.count = ESP_PING_COUNT_INFINITE;
    config.interval_ms = interval_ms;
    config.timeout_ms = interval_ms;
    config.data_size = 32;

    esp_err_t err = esp_ping_new_session(&config, NULL, &gateway_ping);
    if (err == ESP_OK) {
        err = esp_ping_start(gateway_ping);
    }
    if (err != ESP_OK) {
        stop_gateway_ping();
        ESP_LOGE(TAG, "Cannot start gateway ping: %s", esp_err_to_name(err));
        return;
    }

    ESP_LOGI(TAG, "Pinging gateway " IPSTR " every %u ms (requested %u Hz)",
             IP2STR(&ip_info->gw), interval_ms, hz);
}

static void event_handler(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        const wifi_event_sta_disconnected_t *event = data;
        csi_set_link(NULL, NULL);
        stop_gateway_ping();
        ESP_LOGW(TAG, "Disconnected (reason %u). Reconnecting", (unsigned)event->reason);
        ESP_ERROR_CHECK_WITHOUT_ABORT(esp_wifi_connect());
    } else if (base == IP_EVENT && id == IP_EVENT_STA_LOST_IP) {
        csi_set_link(NULL, NULL);
        stop_gateway_ping();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const ip_event_got_ip_t *event = data;
        wifi_ap_record_t ap;
        uint8_t sta_mac[6];
        if (esp_wifi_sta_get_ap_info(&ap) != ESP_OK ||
            esp_wifi_get_mac(WIFI_IF_STA, sta_mac) != ESP_OK) {
            return;
        }
        csi_set_link(ap.bssid, sta_mac);
        ESP_LOGI(TAG, "IPv4 " IPSTR ", AP %02x:%02x:%02x:%02x:%02x:%02x, channel %u",
                 IP2STR(&event->ip_info.ip),
                 ap.bssid[0], ap.bssid[1], ap.bssid[2],
                 ap.bssid[3], ap.bssid[4], ap.bssid[5], (unsigned)ap.primary);
        start_gateway_ping(&event->ip_info);
    }
}

void wifi_sta_init(void)
{
    const char ssid[] = CONFIG_CSI_STA_SSID;
    const char password[] = CONFIG_CSI_STA_PASSWORD;
    wifi_config_t wifi_config = {0};
    const size_t ssid_len = sizeof(ssid) - 1;
    const size_t password_len = sizeof(password) - 1;
    if (ssid_len == 0 || ssid_len > sizeof(wifi_config.sta.ssid) ||
        password_len > sizeof(wifi_config.sta.password) ||
        (password_len > 0 && password_len < 8)) {
        ESP_LOGE(TAG, "Set a valid SSID and password in menuconfig > CSI Wi-Fi collector");
        return;
    }
    memcpy(wifi_config.sta.ssid, ssid, ssid_len);
    memcpy(wifi_config.sta.password, password, password_len);
    wifi_config.sta.threshold.authmode = password_len == 0 ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;

    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_create_default_wifi_sta() == NULL ?
                    ESP_ERR_NO_MEM : ESP_OK);

    wifi_init_config_t config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&config));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_DISCONNECTED,
                                               event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP,
                                               event_handler, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_LOST_IP,
                                               event_handler, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW20));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());
    csi_init();

    ESP_LOGI(TAG, "Connecting to %s", ssid);
    ESP_ERROR_CHECK(esp_wifi_connect());
}
