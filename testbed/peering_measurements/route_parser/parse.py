#!/usr/bin/env python3

import argparse, numpy as np
import gzip
import json
import logging
import sys
import re
import resource

import os
SIDE_DIR = os.environ.get('PEERING_MEASUREMENTS_TMP_DIR', 'tmp')   # where the peer/cone side files go

import parsers.util as util
import parsers.protocols as proto
import parsers.route as route


class CachingBufferedLineReader:
    def __init__(self, fd):
        self.fd = fd
        self.line = None
        self.read = True

    def readline(self):
        if self.read:
            self.line = self.fd.readline()
        else:
            self.read = True
            assert self.line is not None
        return self.line

    def rewind_line(self):
        self.read = False


def show_protocols(reader, outfd):
    header = reader.readline()
    assert header.split() == proto.HEADER_LINE_FIELDS
    results = list()
    line = reader.readline()
    while line:
        m = re.match(proto.SUMMARY_RE, line)
        if not m:
            logging.debug("parse_proto: no match [%s]", line)
            line = reader.readline()
            continue
        line = reader.readline()
        if m.group("proto") not in proto.SUPPORTED:
            logging.debug("parse_proto: %s not supported", m.group("proto"))
            continue
        result = m.groupdict()
        v = util.parse_desc_lines(reader, proto.DETAILS_RE, proto.DETAILS_PARSERS)
        result["details"] = v
        results.append(result)
    json.dump(results, outfd, indent=2)
    return results


def show_route(reader, outfd):
    routes = list()
    network = None
    line = reader.readline()
    while line:
        line = line.strip()
        m = re.match(route.SUMMARY_RE, line)
        assert m, f"Could not parse line: [{line}]"
        if m.group(route.SUMMARY_NETWORK_KEY) is not None:
            network = m.group(route.SUMMARY_NETWORK_KEY)
        rt = m.groupdict()
        rt[route.SUMMARY_NETWORK_KEY] = network
        rt = dict((k, v.strip()) for k, v in rt.items() if v is not None)
        v = util.parse_desc_lines(
            reader, route.DETAILS_RE, route.DETAILS_PARSERS, route.SUMMARY_RE
        )
        rt["attributes"] = v
        line = reader.readline()
        routes.append(rt)
    json.dump(routes, outfd)
    return routes

def show_peers(reader, outfd):
    peers = list()
    customer_advs = []
    network = None
    line = reader.readline()
    pref_to_will_carry,cust_cone = {},{}
    while line:
        line = line.strip()
        m = re.match(route.SUMMARY_RE, line)
        if not m:
            # print(line)
            line = reader.readline()
            continue
        if m.group(route.SUMMARY_NETWORK_KEY) is not None:
            network = m.group(route.SUMMARY_NETWORK_KEY)
        else:
            network = None
        rt = m.groupdict()
        rt[route.SUMMARY_NETWORK_KEY] = network
        rt = dict((k, v.strip()) for k, v in rt.items() if v is not None)
        v = util.parse_desc_lines(
            reader, route.DETAILS_RE, route.DETAILS_PARSERS, route.SUMMARY_RE
        )
        rt["attributes"] = v
        line = reader.readline()

        pref = rt['net']

        first_hop = None
        try:
            rt['attributes']['BGP.as_path']
        except KeyError:
            continue

        as_hops = rt['attributes']['BGP.as_path'].replace("{","").replace("}","").split(' ')
        if not '20473' in as_hops:
            continue

        for as_hop in as_hops:
            if as_hop == "": continue
            as_hop = int(as_hop)
            ## private ASN, VULTR, private ASN, respectively
            if (as_hop >= 64512 and as_hop <= 65534) or as_hop == 20473 or (as_hop >= 4200000000):
                continue
            first_hop = as_hop
            break
        if not first_hop: continue
        city = rt['proto']

        ## look at communities to get the type of peer
        comms = rt['attributes']['BGP.community'].replace("(","").replace(")","").split(' ')
        comms = list([comm.replace(" ","") for comm in comms])
        try:
            lrg_comms = rt['attributes']['BGP.large_community'].replace("(","").split(')')
            lrg_comms = list([comm.replace(" ","") for comm in lrg_comms if comm.strip() != ""])
        except KeyError:
            lrg_comms = []
        ixp = None
        if "20473,100" in comms or sum('20473,100' in lrg_comm for lrg_comm in lrg_comms) > 0:
            tp = 'provider'
        elif "20473,400" in comms or "20473,4000" in comms:
            tp = 'customer'
            customer_advs.append((city, first_hop, rt['attributes']['BGP.next_hop'], tp, rt['net']))
        elif "20473,300" in comms:
            tp = 'privatepeer'
        elif "20473,500" in comms:
            ## internal prefix, ignore
            continue
        elif "20473,200" in comms:
            lc_of_interest = [lrg_comm for lrg_comm in lrg_comms if "20473,200" in lrg_comm]
            n_lc_of_interest = len(lc_of_interest)
            if n_lc_of_interest == 1:
                lrg_comm = lc_of_interest[0]
                tagged = lrg_comm.split(',')[-1].strip()
                if tagged == str(first_hop):
                    ## [2026-12] Vultr now tags a bilateral exchange session with ONE large community that
                    ## names the peer itself (in 2024 it carried two: the exchange and the peer). The
                    ## exchange is no longer given, so it is recorded as None.
                    tp = 'ixp_direct'
                    ixp = 'None'
                else:
                    ## IXP via route server
                    tp = "routeserver"
                    ixp = tagged
            elif n_lc_of_interest == 2:
                tp = 'ixp_direct'
                fnd_drct = False
                prs = [int(lrg_comm.split(',')[-1].strip()) for lrg_comm in lrg_comms]
                if prs[0] != first_hop and prs[1] == first_hop:
                    ixp = prs[0]
                elif prs[0] == first_hop and prs[1] != first_hop:
                    ixp = prs[1]
                else:
                    if not any(str(pr) in as_hops for pr in prs):
                        print('community tag is not next hop')
                        print(prs)
                        print(first_hop)
                        print(rt)
                        print("EXITING")
                        exit(0)
                    else:
                        ## sometimes the advertisements are muddled
                        print("Note --- encountered weird AS path")
                        continue
            else:
                print('weahh')
                print(rt)
                print(lrg_comms)
                print("EXITING")
                exit(0)
            if ixp is None:
                print('none ixp')
                print(rt)
                print("EXITING")
                exit(0)
        else:
            print('no type match')
            print(rt)
            continue

        peers.append((city, first_hop, rt['attributes']['BGP.next_hop'], tp, ixp))

        ### Record which ASes will carry traffic from this prefix to Vultr
        if not tp == 'provider':
            prev_as_hop = None
            for as_hop in as_hops:
                if not as_hop.isdigit(): continue   # "" and BIRD's "..." (a path too long to print in full)
                as_hop = int(as_hop)
                ## private ASN, VULTR, private ASN, respectively
                if (as_hop >= 64512 and as_hop <= 65534) or as_hop == 20473 or (as_hop >= 4200000000):
                    continue
                try:
                    cust_cone[as_hop][as_hop] = None
                except KeyError:
                    cust_cone[as_hop] = {as_hop: None}
                try:
                    pref_to_will_carry[pref].append(as_hop)
                except KeyError:
                    pref_to_will_carry[pref] = [as_hop]
                if not prev_as_hop is None:
                    try:
                        cust_cone[prev_as_hop][as_hop] = None
                    except KeyError:
                        cust_cone[prev_as_hop] = {as_hop: None}
                    
                prev_as_hop = as_hop
        # if np.random.random() > .9999:break

    with open(os.path.join(SIDE_DIR, 'pref_to_will_carry.csv'),'w') as f:
        for pref, _peers in pref_to_will_carry.items():
            _peers = list(set(_peers))
            for peer in _peers:
                f.write("{},{}\n".format(pref,peer))
    with open(os.path.join(SIDE_DIR, 'cc_from_routes.csv'), 'w') as f: 
        for as_parent in cust_cone:
            for as_child in cust_cone[as_parent]:
                f.write("{},{}\n".format(as_parent,as_child))

    for city, first_hop, bgp_nh, tp, ixp in sorted(list(set(peers)), key = lambda el : el[0]):
        outfd.write("{},{},{},{},{}\n".format(city,first_hop,bgp_nh,tp,ixp))
    with open(os.path.join(SIDE_DIR, 'customer_info.txt'),'w') as f:
        for city, first_hop, bgp_nh, tp, cpfx in sorted(list(set(customer_advs)), key = lambda el : el[0]):
            f.write("{},{},{},{},{}\n".format(city,first_hop,bgp_nh,tp,cpfx))
   
    return peers


def create_parser():
    desc = """Parse BIRD output into JSON data"""
    cmdparser = argparse.ArgumentParser(description=desc)
    cmdparser.add_argument(
        "--in",
        dest="infn",
        metavar="FILE",
        required=True,
        type=str,
        help="Input file (with BIRD output), - for STDIN",
    )
    cmdparser.add_argument(
        "--out",
        dest="outfn",
        metavar="FILE",
        required=True,
        type=str,
        help="Output file (JSON)",
    )
    cmd = cmdparser.add_mutually_exclusive_group(required=True)
    cmd.add_argument(
        "--protocols",
        dest="parser",
        action="store_const",
        const=show_protocols,
        help="Parse the output of `show protocols`",
    )
    cmd.add_argument(
        "--route",
        dest="parser",
        action="store_const",
        const=show_route,
        help="Parse the output of `show route`",
    )
    cmd.add_argument(
        "--peers",
        dest="parser",
        action="store_const",
        const=show_peers,
        help="Parse the output of `show route`",
    )
    return cmdparser


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1 << 33, 1 << 33))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 35, 1 << 35))
    logging.basicConfig(format="%(message)s", level=logging.NOTSET)

    cmdparser = create_parser()
    opts = cmdparser.parse_args()

    if opts.infn == "-":
        opts.fd = sys.stdin
    else:
        opts.fd = open(opts.infn, "r", encoding="utf8")
    reader = CachingBufferedLineReader(opts.fd)

    if opts.outfn.endswith(".gz"):
        outfd = gzip.open(opts.outfn, "wt", encoding="utf8")
    else:
        outfd = open(opts.outfn, "w", encoding="utf8")

    opts.parser(reader, outfd)

    opts.fd.close()
    outfd.close()


if __name__ == "__main__":
    sys.exit(main())
