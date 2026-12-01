import { contextBridge, ipcRenderer } from 'electron'
import { IPC_PICK_VIDEO, type DesktopApi } from '../shared/api'

const api: DesktopApi = {
  pickVideo: () => ipcRenderer.invoke(IPC_PICK_VIDEO)
}

contextBridge.exposeInMainWorld('api', api)
