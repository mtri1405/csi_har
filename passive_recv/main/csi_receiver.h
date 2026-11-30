#ifndef CSI_RECEIVER_H
#define CSI_RECEIVER_H

#include <stdint.h>

void csi_init(void);
void csi_set_link(const uint8_t *bssid, const uint8_t *sta_mac);

#endif
