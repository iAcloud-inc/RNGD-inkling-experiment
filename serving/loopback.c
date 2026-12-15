/* Restrict wildcard listeners created by the local Mooncake test clients. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
int bind(int fd, const struct sockaddr *a, socklen_t n) {
    int (*call)(int,const struct sockaddr *,socklen_t)=dlsym(RTLD_NEXT,"bind");
    if (!call) { errno=ENOSYS;return -1; }
    if (a && a->sa_family==AF_INET && n==sizeof(struct sockaddr_in)) {
        struct sockaddr_in tmp=*(const struct sockaddr_in *)a;
        if (tmp.sin_addr.s_addr==htonl(INADDR_ANY)) {
            tmp.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
            return call(fd,(const struct sockaddr *)&tmp,n);
        }
    }
    if (a && a->sa_family==AF_INET6 && n==sizeof(struct sockaddr_in6)) {
        struct sockaddr_in6 tmp=*(const struct sockaddr_in6 *)a;
        if (IN6_IS_ADDR_UNSPECIFIED(&tmp.sin6_addr)) {
            int only=0;socklen_t size=sizeof(only);
            if (getsockopt(fd,IPPROTO_IPV6,IPV6_V6ONLY,&only,&size) || only) tmp.sin6_addr=in6addr_loopback;
            else tmp.sin6_addr=(struct in6_addr) { .s6_addr={0,0,0,0,0,0,0,0,0,0,255,255,127,0,0,1} };
            return call(fd,(const struct sockaddr *)&tmp,n);
        }
    }
    return call(fd,a,n);
}
